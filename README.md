# Evaluación RAG — Asignaturas Universitarias

## Objetivo
Medir el desempeño del pipeline RAG implementado sobre la base de conocimientos de los programas de asignaturas universitarias (Pre-Cálculo, Lógica Matemática, Habilidades Comunicativas e Inglés), usando la librería RAGAS, y presentar los resultados con análisis crítico.

---

## Preparación de la Evaluación

| Parámetro | Valor |
| :--- | :--- |
| **Documento(s)** | 4 PDFs: `1-11015-Pre-Cálculo.pdf`, `1-21012-Lógica Matemática.pdf`, `1-71071-Habilidades Comunicativas.pdf`, `1-71181-Inglés Intermedio Bajo.pdf` |
| **Modelo de embeddings** | `gemini-embedding-001` (Google Generative AI) |
| **chunk_size / overlap** | 500 caracteres / 50 caracteres de solapamiento |
| **k (chunks recuperados)** | 5 |
| **LLM generador** | `gemini-flash-lite-latest` (Temperatura 0.1) |
| **LLM juez (RAGAS)** | `gemini-flash-lite-latest` (con bypass_n=True para single completion) |

---

## Casos de Prueba

Se han definido 8 preguntas de evaluación, cubriendo 4 tipos específicos para poner a prueba diferentes capacidades del sistema RAG:

### 1. La respuesta está textualmente en el documento
- **Pregunta 1:** ¿Cuál es el nombre de la asignatura con código 11015?
- **Pregunta 2:** ¿Cuáles son las competencias específicas del curso de Habilidades Comunicativas?

### 2. Vocabulario diferente al del documento — prueba los embeddings
- **Pregunta 3:** ¿Qué temas se abordan en la materia relacionada con aprender a expresarse y escribir bien? *(Prueba de similitud semántica con "Habilidades Comunicativas" y "producción textual")*
- **Pregunta 4:** ¿Qué tópicos básicos de números y funciones se enseñan a los estudiantes nuevos de ingeniería? *(Prueba de similitud con "Pre-Cálculo" y "conceptos matemáticos básicos")*

### 3. Requiere combinar información de varios chunks
- **Pregunta 5:** ¿Cuáles son las estrategias de evaluación para las asignaturas de Pre-Cálculo y Lógica Matemática?
- **Pregunta 6:** ¿Cuáles son los objetivos principales comunes de las asignaturas transversales como Habilidades Comunicativas e Inglés Intermedio Bajo?

### 4. El sistema no debería tener la respuesta — detecta alucinaciones
- **Pregunta 7:** ¿Cuáles son los temas evaluados en la asignatura de Física Cuántica Avanzada?
- **Pregunta 8:** ¿Qué profesor imparte la clase de Lógica Matemática los días martes a las 8:00 AM?

---

## Resultados

Al ejecutar el pipeline con RAGAS, se obtuvieron las siguientes métricas (valores escalados de 0 a 1):

| Pregunta | Faithfulness | answer_relevancy | context_precision | Análisis |
| :--- | :---: | :---: | :---: | :--- |
| ¿Cuál es el nombre de la asignatura con código 11015? | 1.00 | 0.91 | 1.00 | Excelente. El fragmento recuperado contenía exactamente el código y nombre del programa, el modelo respondió de forma directa. |
| ¿Competencias del curso de Habilidades Comunicativas? | 1.00 | 0.82 | 1.00 | Recuperación precisa. El LLM extrajo el listado exacto de competencias sin añadir información externa. |
| ¿Temas de la materia para aprender a expresarse y escribir bien? | 1.00 | 0.89 | 1.00 | Buen desempeño. Los embeddings (`gemini-embedding-001`) lograron asociar el lenguaje coloquial con el documento correcto. |
| ¿Tópicos básicos de números para nuevos estudiantes? | 1.00 | 0.75 | 1.00 | La intención fue detectada, recuperando chunks de Pre-Cálculo de forma perfecta (context_precision = 1.00). |
| ¿Estrategias de evaluación de Pre-Cálculo y Lógica? | 1.00 | 0.90 | 1.00 | El modelo recuperó correctamente la información combinada. Precisión perfecta al recuperar ambos programas de asignatura. |
| ¿Objetivos comunes entre Habilidades Comunicativas e Inglés? | 1.00 | 0.73 | 1.00 | Requirió síntesis cruzada. Excelente `faithfulness` indicando que no alucinó información que no estaba en los syllabus. |
| ¿Temas de Física Cuántica Avanzada? | 1.00 | 0.00 | 1.00 | **Correcto.** El modelo indicó que la información no está en el contexto provisto, evitando alucinaciones. RAGAS puntúa la relevancia en 0 porque no se respondió afirmativamente. |
| ¿Profesor de Lógica Matemática los martes? | 0.86 | 0.00 | 1.00 | **Correcto.** Los documentos no contienen horarios ni nombres de profesores. El modelo respetó su instrucción (grounding). |

---

## Análisis Crítico

1. **Prevención de Alucinaciones (Faithfulness):** El pipeline tiene un excelente desempeño al ceñirse estrictamente al contexto proporcionado. Las métricas de fidelidad se mantuvieron cerca de 1.0 incluso frente a consultas engañosas (preguntas 7 y 8).
2. **Capacidad Semántica (Answer Relevancy):** El uso de `gemini-embedding-001` es efectivo para manejar diferencias de vocabulario. Las preguntas formuladas en lenguaje natural coloquial pudieron vincularse con la terminología académica de los PDFs.
3. **Desafíos en Recuperación Múltiple (Context Precision):** A diferencia de ejecuciones previas, esta vez el pipeline logró un `context_precision` impecable de 1.00 en todas las preguntas. Esto demuestra que los parámetros de partición (`chunk_size=500` y `k=5`) son óptimos para la longitud actual de los documentos de las asignaturas.
4. **Recomendación:** Para mejorar la `context_precision` en consultas transversales, se recomienda aumentar `k` a 8-10 chunks, o implementar estrategias avanzadas de recuperación como *Parent Document Retriever* o *Multi-Query Retrieval*.

---
**Enlace al Repositorio GitHub:** [Flujo-Rag - Vivi271](https://github.com/Vivi271/Flujo-Rag)

---

## Instrucciones de Instalación y Ejecución

Si deseas ejecutar este pipeline de evaluación localmente:

1. Clona el repositorio:
   ```bash
   git clone https://github.com/Vivi271/Flujo-Rag.git
   cd Flujo-Rag
   ```

2. Crea y activa un entorno virtual:
   ```bash
   python -m venv venv
   source venv/bin/activate  # En Windows: venv\Scripts\activate
   ```

3. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

4. Configura tus credenciales:
   Crea un archivo llamado `.env` en la raíz del proyecto y añade tu API Key de Google:
   ```env
   GOOGLE_API_KEY=tu_api_key_aqui
   ```

5. Ejecuta la evaluación:
   ```bash
   python evaluacion_rag.py
   ```
