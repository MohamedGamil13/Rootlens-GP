# Component 3 — Event & Template Extraction

**Status:** Under design — decisions pending

ده أول Component بيبدأ يحوّل الـ Logs من مجرد Text إلى معلومات منظمة يمكن فهمها وتحليلها.

## 1. Responsibility

عندنا هنا مهمتين مختلفتين:

### A. Template Extraction

اكتشاف الـ Structural Pattern المتكرر في الـ Logs، واستخراج الـ Variables.

### B. Event & Semantic Extraction

فهم الحدث الذي تصفه الرسالة، واستخراج الـ Entities والـ Relations والمعلومات المرتبطة به.

**مثال:**

* `Database connection failed for host 192.168.1.10`

* `Database connection failed for host 192.168.1.20`

* **الـ Template:** `Database connection failed for host <*>`

* **لكن الـ Event Meaning:** `Database Connection Failure`

الـ Template يشرح شكل الرسالة، والـ Event يشرح معناها.

## 2. Input

ناتج Component 2:

```
{
  "record_id": "rec_001",
  "case_id": "case_001",
  "service_name": "PaymentService",
  "timestamp": "2026-12-12T10:30:00",
  "severity": "ERROR",
  "original_message": "Database connection failed for host 192.168.1.10",
  "normalized_message": "Database connection failed for host <*>",
  "data_quality_flags": []
}

```

## 3. Algorithms & Techniques

هنقسمها حسب المهمة بدل ما نحط كل الـ Techniques في مجموعة واحدة.

### A. Template Extraction

| Algorithm / Technique | How it works | Advantages | Limitations | 
| ----- | ----- | ----- | ----- | 
| **Regex / Rule-based Parsing** | Patterns مكتوبة مسبقًا | سريع ومتحكم فيه | يحتاج صيانة مستمرة | 
| **Drain** | Tree-based online log parsing | سريع ومناسب للـ Repeated Templates | يعتمد على إعداداته وقد يتأثر بتغير الـ Templates | 
| **Spell** | يعتمد على Longest Common Subsequence | يقارن تسلسلات الكلمات | قد تكون المقارنة مكلفة نسبيًا | 
| **IPLoM** | يقسم الـ Logs إلى Partitions باستخدام خصائصها | منهج مختلف عن Drain | يعتمد على جودة الـ Partitioning | 
| **LLM-based Parsing** | يفهم الرسائل ويستخرج Structure | مرن مع الصيغ المعقدة | أعلى تكلفة وقد ينتج نتائج غير دقيقة | 

اقتراحي: **Drain** يكون الـ Main Parser، مع مقارنة تجريبية بـ **Spell** أو **IPLoM** قبل اعتماد الاختيار النهائي.
مش محتاجين ننفذ كل الـ Algorithms. نختار عددًا محدودًا ونقارن النتائج.

### B. Event & Information Extraction

هنا عندنا 3 تقنيات أساسية:

1. **Rule Extraction (RE):**
   استخراج معلومات من الـ Known Logging Patterns.

   * مثال:
     `Database connection failed: host=192.168.1.10, port=5432, error=timeout`

   * Output:
     `(Database, hasHost, 192.168.1.10)`
     `(Database, hasPort, 5432)`
     `(Connection, hasError, timeout)`
     الفكرة إننا نستغل الـ Structured Patterns الموجودة في الـ Logs.

2. **Open Information Extraction (OpenIE):**
   استخراج العلاقات الموجودة في النص وتحويلها إلى Semantic Triples:
   

   $$
   (\text{Subject}, \text{Predicate}, \text{Object})
   $$

   * مثال: `PaymentService called DatabaseService` $\rightarrow$ `(PaymentService, called, DatabaseService)`

   * مثال: `DatabaseService rejected connection` $\rightarrow$ `(DatabaseService, rejected, Connection)` وده الأسلوب اللي استخدمه LogKG مع Rule Extraction لاستخراج Rule Triples وSemantic Triples من الـ Log Templates (`merged_RCA_papers.pdf`).

3. **LLM-based Semantic Extraction:**
   نستخدم LLM لاستخراج معلومات منظمة من الحالات التي يصعب على الـ Rules أو OpenIE التعامل معها.

   * مثال:
     `Connection pool exhausted. Failed to acquire database connection after 3000ms.`

   * Output محتمل:

     ```
     {
       "event_type": "database_connection_failure",
       "component": "connection_pool",
       "failure_reason": "pool_exhausted"
     }
     
     ```

   لازم نتحقق إن كل معلومة في الـ Output مدعومة بالـ Evidence، وما نسمحش للـ LLM باختراع تفاصيل مش موجودة.

### C. Semantic Alignment — مرحلة محتملة

بعد استخراج الـ Events، ممكن نحتاج نوحّد الأحداث المتشابهة في المعنى.

* مثال:
  `Database connection failed`
  `Unable to connect to database`
  `Database` connection error

* **Techniques محتملة:**

  * Sentence Embeddings.

  * BERT-based Embeddings.

  * Clustering مثل DBSCAN أو HDBSCAN.

  * Similarity-based Entity Alignment.

ودي نقطة مهمة في LogKG: استخراج الأحداث وEntity Alignment مهمتان منفصلتان؛ استخراج الحدث لا يعني تلقائيًا توحيد كل الأحداث المتشابهة (`merged_RCA_papers.pdf`).

## 4. Output

أنا أقترح إن الـ Output الأساسي يكون **Structured Event Objects**، مع إمكانية استخراج Triples منها.

مثال:

```
{
  "event_id": "event_001",
  "record_id": "rec_001",
  "case_id": "case_001",

  "service": "PaymentService",
  "timestamp": "2026-12-12T10:30:00",

  "template_id": "template_015",
  "template": "Database connection failed for host <*>",

  "parameters": {
    "host": "192.168.1.10"
  },

  "event_type": "database_connection_failure",

  "entities": [
    {
      "name": "Database",
      "type": "component"
    },
    {
      "name": "PaymentService",
      "type": "service"
    }
  ],

  "relations": [
    {
      "subject": "PaymentService",
      "predicate": "failed_to_connect_to",
      "object": "Database"
    }
  ],

  "evidence": {
    "original_record_id": "rec_001",
    "original_message": "Database connection failed for host 192.168.1.10"
  },

  "extraction": {
    "template_method": "Drain",
    "semantic_method": "OpenIE",
    "confidence": null
  }
}

```

ده Proposed Schema وليس قرارًا نهائيًا. والـ `confidence` هنا لازم يكون مرتبطًا بطريقة استخراج قابلة للتقييم، مش مجرد رقم يخرجه الـ LLM.

**ليه Event Objects؟** لأنها سهلة الاستخدام في المراحل التالية، ونقدر نستخرج منها Knowledge Graph Triples وقت ما نحتاج.

## 5. Decisions Needed

دي أهم القرارات اللي لسه محتاجين نحسمها:

| \# | Decision | الخيارات | 
| ----- | ----- | ----- | 
| **1** | **Main Template Parser** | Drain / Spell / IPLoM / Hybrid | 
| **2** | **Parser Evaluation** | مقارنة Algorithms على عينة من Dataset | 
| **3** | **Rule Extraction** | Rules ثابتة أم Rules مستخرجة من Patterns؟ | 
| **4** | **OpenIE** | استخدام OpenIE جاهز أم LLM-based Extraction؟ | 
| **5** | **Semantic Understanding** | Rules / Embeddings / Classifier / LLM | 
| **6** | **LLM Usage** | لكل Template أم Selective Fallback؟ | 
| **7** | **Output Representation** | Triples / Event Objects / Hybrid | 
| **8** | **Entity Alignment** | داخل Component 3 أم مرحلة لاحقة؟ | 
| **9** | **Confidence** | إزاي نقيس جودة كل نوع من الاستخراج؟ | 
| **10** | **Event Granularity** | هل Log واحد ممكن يحتوي أكثر من Event؟ | 

## 6. Challenges

1. **Template Drift:** ممكن نفس الـ Event يتسجل بصيغ مختلفة مع مرور الوقت.

2. **Semantic Ambiguity:** كلمتين قريبين في المعنى مش بالضرورة يشيروا لنفس المشكلة.

3. **Multiple Events in One Log:** رسالة واحدة ممكن تصف أكثر من حدث أو علاقة، فلازم ما نفترضش إن كل Log = Event واحد.

4. **Incorrect Extraction:** OpenIE أو LLM ممكن يستخرجوا علاقة غير دقيقة أو يسيئوا فهم النص.

5. **Parameter Preservation:** لازم نحتفظ بالقيم المهمة مثل Error Codes وPorts وLatency.

6. **High LLM Cost:** الـ Dataset كبيرة، وإرسال كل Log إلى LLM مش عملي.

7. **Entity Duplication:** ممكن نفس الـ Service أو Component يظهر بأسماء مختلفة، وبالتالي الـ Knowledge Graph يبقى فيه Nodes مكررة.

8. **Evidence Traceability:** لازم كل Event وكل Relation نقدر نرجعهم إلى الـ Original Log Record.

## 7. My Suggestions

دي رؤيتي المبدئية لتصميم Component 3:

| Stage | My Recommendation | Reason | 
| ----- | ----- | ----- | 
| **Template Parsing** | Drain + Evaluation against alternatives | سريع وعملي كبداية | 
| **Parameter Extraction** | Parser output + targeted Rules | الحفاظ على القيم المهمة | 
| **Rule Extraction** | Known-format Rules | دقيق ورخيص للـ Structured Patterns | 
| **Semantic Extraction** | OpenIE + Selective LLM | استخراج العلاقات مع التعامل مع الحالات الصعبة | 
| **Semantic Alignment** | Embeddings + Clustering | تقليل تكرار الـ Entities | 
| **Output** | Event Objects + Derived Triples | مرونة في الاستخدام لاحقًا | 
| **Evidence** | Original Record References | منع فقدان مصدر أي استنتاج | 

لكن