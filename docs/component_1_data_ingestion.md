# Component 1 — Data Ingestion & Upload

**Status:** Basic design agreed

> ده بيستقبل الـ Files أياً كان عددها ويحولها لـ Records

---

## 1. Responsibility
مسؤول عن استقبال وقراءة الـ Log Files من مصادر مختلفة وتحويلها إلى Records قابلة للمعالجة، بدون إجراء Cleaning أو Semantic Analysis عليها.

يعني هو مسؤول عن:
- قراءة الملفات.
- اكتشاف الـ File Format.
- التأكد إن الملف قابل للقراءة.
- قراءة البيانات على أجزاء (Chunked Reading).
- الحفاظ على الـ Original Data.
- الاحتفاظ بمعلومات مصدر كل Record.

**مش مسؤول عن:** اكتشاف الـ Anomalies، تنظيف الـ Logs، استخراج الـ Templates أو تحديد الـ Root Cause.

---

## 2. Input
الـ Input المتوقع:

| Input | Description |
| :--- | :--- |
| **Log Files** | ملفات الـ Logs نفسها |
| **File Format** | Parquet, CSV, JSONL وغيرها |
| **Dataset Metadata** | System, Fault Case, Service |
| **Source Metadata** | File Name, File Path, Source ID |
| **Optional Traces** | Trace files لو قررنا دعمها |

بالنسبة للـ MVP، اقتراحي نبدأ بـ Parquet لأن الـ Dataset الحالية بتستخدمه، وبعدها نضيف CSV وJSONL.

---

## 3. Output
Structured Raw Log Records، مع الاحتفاظ بالـ Original Fields.

مثال توضيحي:
```json
{
  "record_id": "rec_001",
  "case_id": "case_001",
  "service_name": "PaymentService",
  "source_file": "payment_logs.parquet",
  "raw_timestamp": "2026-12-12 10:30:00",
  "raw_message": "Payment failed for order 1001",
  "raw_fields": {
    "level": "ERROR"
  }
}
```
ده مثال على شكل موحد مقترح، مش Schema نهائي معتمد.

---

## 4. Algorithms & Technologies

| Technology / Technique | Purpose |
| :--- | :--- |
| **Polars** | Efficient DataFrame processing and reading |
| **PyArrow** | Parquet reading and columnar data access |
| **Chunked Reading** | قراءة البيانات على أجزاء |
| **Format Detection** | تحديد نوع الملف |
| **Schema Inspection** | فحص الأعمدة والـ Data Types |
| **Pydantic** | Validation للـ Input Schema |

مش محتاجين دلوقتي Kafka أو Spark؛ لأننا بنبدأ بملفات Dataset Offline، ومش عندنا لسه متطلبات Streaming تثبت احتياجنا ليهم.

---

## 5. Decisions Needed

| Decision | Current Status |
| :--- | :--- |
| **Supported formats** | Parquet أولًا، والباقي لاحقًا — اقتراح |
| **Logs only or Logs + Traces** | لسه محتاج قرار |
| **Chunk size** | يتحدد بالتجربة وقياس الذاكرة |
| **Unified raw schema** | محتاج اعتماد |
| **Handling corrupted files** | محتاج تحديد سياسة واضحة |
| **Preserve source metadata** | متفقين عليه |

---

## 6. Challenges / Key Considerations
1. **Large Datasets:** قراءة ملايين الـ Log Records بدون استهلاك RAM بشكل مبالغ فيه.
2. **Different Schemas:** اختلاف أسماء الأعمدة بين الأنظمة.
3. **Corrupted Records:** وجود Records غير قابلة للقراءة.
4. **Data Boundaries:** الحفاظ على ارتباط كل Log بالـ Fault Case والـ Service.
5. **Trace Integration:** التعامل مع Traces لو قررنا دعمها.
6. **Data Integrity:** عدم فقدان أو تغيير الـ Original Data.

---

## 7. My Suggestions
- ابدأ بـ Parquet فقط في أول MVP.
- استخدم Polars أو PyArrow للـ Chunked Reading.
- احتفظ بـ `case_id`, `service_name`, `source_file`, و`record_id`.
- لا تعمل أي Filtering أو Normalization هنا.
- اجعل الـ Ingestion مستقلًا عن طريقة تشغيل التطبيق؛ يقرأ من Dataset محلية الآن، ويمكن لاحقًا استخدامه مع Backend Upload أو Streaming Adapter.

**الهدف:** أي Data Source جديدة نقدر نوصلها للـ Pipeline من خلال Adapter من غير ما نغير باقي الـ Components.