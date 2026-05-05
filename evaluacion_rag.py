import os
import time
import sys

from dotenv import load_dotenv

# ── LangChain (pipeline RAG) ────────────────────────────────────────────────
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

# ── RAGAS (evaluación) ────────────────────────────────────────────────
from ragas import evaluate, EvaluationDataset, RunConfig
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

import pandas as pd

# ── 1. Configuración del entorno ─────────────────────────────────────────────
load_dotenv()
API_KEY = os.getenv('GOOGLE_API_KEY')

if not API_KEY:
    print("[ERROR] GOOGLE_API_KEY no encontrado en el archivo .env")
    sys.exit(1)

# ── 2. Modelos para el Pipeline RAG (LangChain) ──────────────────────────────
embeddings_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=API_KEY
)

llm = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest",
    google_api_key=API_KEY,
    temperature=0.1,
    max_retries=3
)

# ── 3. Carga y procesamiento de documentos ───────────────────────────────────
pdf_dir = 'pdfs'
pdf_files = sorted([f for f in os.listdir(pdf_dir) if f.endswith('.pdf')])

documents = []
for pdf_file in pdf_files:
    ruta = os.path.join(pdf_dir, pdf_file)
    loader = PyPDFLoader(ruta)
    documents.extend(loader.load())

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=['\n\n', '\n', '.', ' ']
)
chunks = text_splitter.split_documents(documents)

# Base de datos vectorial
PERSIST_DIR = './chroma_db_eval'
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings_model,
    persist_directory=PERSIST_DIR,
    collection_name="eval_rag",
    collection_metadata={'hnsw:space': 'cosine'}
)
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

# ── 4. Pipeline RAG ──────────────────────────────────────────────────────────
def rag_pipeline(pregunta):
    fragmentos = retriever.invoke(pregunta)
    contexto = "\n\n".join([doc.page_content for doc in fragmentos])
    prompt = (
        "Usa el siguiente contexto para responder la pregunta.\n"
        f"Contexto: {contexto}\nPregunta: {pregunta}"
    )
    respuesta = llm.invoke(prompt)
    content = respuesta.content
    if isinstance(content, list):
        content = "".join(
            [item.get("text", "") if isinstance(item, dict) else str(item)
             for item in content]
        )
    return {"fragmentos": fragmentos, "respuesta": content}

# ── 5. Casos de prueba (mínimo 8) ────────────────────────────────────────────
muestras_evaluacion = [
    {"user_input": "¿Nombre de asignatura con código 11015?",
     "reference": "Pre-Cálculo"},
    {"user_input": "¿Competencias de Habilidades Comunicativas?",
     "reference": "Comprensión lectora, producción textual y comunicación oral"},
    {"user_input": "¿Temas para aprender a expresarse y escribir bien?",
     "reference": "Argumentación, tipología textual y oralidad"},
    {"user_input": "¿Tópicos de números/funciones para ingeniería?",
     "reference": "Pre-Cálculo: Funciones, trigonometría, logaritmos"},
    {"user_input": "¿Estrategias de evaluación de Pre-Cálculo y Lógica?",
     "reference": "Exámenes parciales, talleres y quices"},
    {"user_input": "¿Objetivos comunes de Habilidades e Inglés?",
     "reference": "Desarrollar comunicación e interpretación textual"},
    {"user_input": "¿Temas evaluados en Física Cuántica Avanzada?",
     "reference": "No se encontró información en el texto."},
    {"user_input": "¿Profesor de Lógica Matemática los martes 8:00 AM?",
     "reference": "No se encontró información en el texto."},
]

# ── 6. Generar respuestas del pipeline ───────────────────────────────────────
registros = []
print("\n" + "="*70)
print("🚀 INICIANDO EVALUACIÓN DEL PIPELINE RAG")
print("="*70 + "\n")

print("📚 Paso 1: Generando respuestas del sistema para los 8 casos de prueba...")

try:
    for i, muestra in enumerate(muestras_evaluacion, 1):
        pregunta = muestra["user_input"]
        print(f"   [{i}/8] Pregunta: {pregunta}")
        resultado = rag_pipeline(pregunta)

        registros.append({
            "user_input": pregunta,
            "retrieved_contexts": [doc.page_content for doc in resultado["fragmentos"]],
            "response": resultado["respuesta"],
            "reference": muestra["reference"]
        })
        time.sleep(5)  # Pausa para evitar Rate Limits (15 RPM)

    print("\n✅ Generación completada. Preparando dataset para RAGAS...")

    # Wrappers para LangChain (necesarios para evaluate() en modo legacy)
    llm_juez = LangchainLLMWrapper(llm)
    
    # ── FIX: Forzar n=1 para evitar error de múltiples candidatos en Gemini Lite ──
    llm_juez.bypass_n = True
    # ─────────────────────────────────────────────────────────────────────────────

    embeddings_juez = LangchainEmbeddingsWrapper(embeddings_model)

    dataset = EvaluationDataset.from_list(registros)
    run_config = RunConfig(max_workers=1)

    print("\n⚖️  Paso 2: Evaluando con Inteligencia Artificial (Juez RAGAS)...")
    print("   (Evaluará Fidelidad, Relevancia y Precisión del Contexto)")

    resultados = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
        ],
        llm=llm_juez,
        embeddings=embeddings_juez,
        run_config=run_config
    )
    df = resultados.to_pandas()

except Exception as e:
    print(f"\n❌ ERROR: {e}")
    print("La evaluación ha fallado.")
    sys.exit(1)

# ── 8. Mostrar y exportar resultados ─────────────────────────────────────────
df.to_csv("resultados_ragas.csv", index=False)

print("\n" + "="*70)
print("📊 RESULTADOS FINALES DE LA EVALUACIÓN RAGAS")
print("="*70)
print("Las métricas van de 0 a 1 (donde 1 es el puntaje perfecto).\n")

import textwrap

columnas_mostrar = ['user_input', 'response', 'faithfulness', 'answer_relevancy', 'context_precision']
try:
    df_print = df[columnas_mostrar].copy()
    df_print = df_print.rename(columns={
        'user_input': 'Pregunta',
        'response': 'Respuesta',
        'faithfulness': 'Fidelidad',
        'answer_relevancy': 'Relevancia',
        'context_precision': 'Precisión'
    })
    
    # Ajustar el ancho de las columnas de texto para la terminal
    df_print['Pregunta'] = df_print['Pregunta'].apply(lambda x: textwrap.fill(str(x), width=35))
    df_print['Respuesta'] = df_print['Respuesta'].apply(lambda x: textwrap.fill(str(x), width=50))
    
    # Redondear métricas a 2 decimales para que sea más legible
    for col in ['Fidelidad', 'Relevancia', 'Precisión']:
        df_print[col] = pd.to_numeric(df_print[col], errors='coerce')
        df_print[col] = df_print[col].apply(lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A")

    try:
        print(df_print.to_markdown(index=False, tablefmt="grid"))
    except ImportError:
        print(df_print.to_string(index=False))
except KeyError as e:
    print(f"Columnas disponibles: {list(df.columns)}")
    print(df.to_string(index=False))

print("\n" + "="*70)
print("📁 NOTA: El reporte completo se ha guardado en 'resultados_ragas.csv'")
print("="*70 + "\n")
