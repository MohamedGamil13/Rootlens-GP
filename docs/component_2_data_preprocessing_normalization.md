# Component 2 — Data Preprocessing & Normalization

**Status:** Basic design agreed

---

## 1. Responsibility
مسؤول عن تحويل الـ Raw Log Records إلى Records موحدة وقابلة للتحليل، مع الحفاظ على المعلومات الأصلية.
الهدف مش مجرد Cleaning؛ الهدف إننا نقلل اختلافات الـ Formats ونجهز البيانات للـ Template Extraction.

**المسؤوليات:**
1. Schema Normalization.
2. Data Quality Checks.
3. Timestamp Normalization.
4. Message Normalization.
5. Metadata Enrichment.
6. التعامل مع Duplicates والـ Malformed Records بطريقة لا تفقدنا Evidence مهمة.

---

## 2. Input
الـ Input هو ناتج Component 1:
```json
{
  "record_id": "rec_001",
  "case_id": "case_001",
  "service_name": "PaymentService",
  "raw_timestamp": "2026-12-12 10:30:00",
  "raw_message": "Payment failed for order 1001",
  "raw_fields": {
    "level": "ERROR"
  }
}
```

---

## 3. Processing Techniques & Algorithms

| Technique | Purpose | Example |
| :--- | :--- | :--- |
| **Schema Mapping** | توحيد أسماء الأعمدة | `ts` $\rightarrow$ `timestamp` |
| **Type Conversion** | توحيد أنواع البيانات | `String` $\rightarrow$ `Timestamp` |
| **Timestamp Parsing** | قراءة صيغ التوقيت المختلفة | Seconds / ms / $\mu\text{s}$ |
| **Data Quality Validation** | تحديد السجلات غير السليمة | Invalid timestamp |
| **Regex / Pattern Matching** | استخراج أو تحديد أنماط معروفة | UUID, IP, Error Code |
| **Duplicate Detection** | اكتشاف السجلات المتكررة | Exact duplicate |
| **Message Normalization** | إنشاء نسخة مناسبة للـ Parsing | Masking selected variable values |

> **ملاحظة مهمة:** مش كل الأرقام تتشال أو تتحول إلى `<ID>`؛ لأن أرقام زي HTTP Status Codes وPorts وLatency ممكن تكون Evidence مهمة.

---

## 4. Output
Normalized Log Records.

مثال:
```json
{
  "record_id": "rec_001",
  "case_id": "case_001",
  "service_name": "PaymentService",

  "timestamp": "2026-12-12T10:30:00",
  "timestamp_valid": true,

  "severity": "ERROR",

  "original_message": "Payment failed for order 1001",
  "normalized_message": "Payment failed for order <*>",

  "data_quality_flags": [],
  "parsing_status": "success",

  "source_file": "payment_logs.parquet"
}
```
ده الشكل التوضيحي للـ Output، مع مراعاة إننا لازم نحدد Timezone لو كانت متاحة، وما نفترضش UTC لو المصدر مش موضحها.

---

## 5. Agreed Decisions
دي قرارات اتفقنا عليها بالفعل:
- `original_message` يفضل كما هو، بدون تغيير.
- `normalized_message` يكون نسخة منفصلة.
- الاحتفاظ بالقيم المهمة بدل حذفها.
- عدم حذف Record لمجرد إن بعض الـ Metadata ناقصة؛ نضيف Quality Flags.
- الحفاظ على Source References علشان نقدر نرجع للـ Original Evidence.

---

## 6. Decisions Needed

| Decision | Status |
| :--- | :--- |
| **Timestamp canonical format** | محتاج تحديد |
| **Timezone handling** | محتاج تحديد |
| **Duplicate policy** | محتاج تحديد |
| **Normalization rules** | محتاجة تحديد لكل نوع Variable |
| **Invalid record policy** | Preserve + flag هو الاتجاه المقترح |
| **Missing metadata policy** | Preserve + flag هو الاتجاه المقترح |
| **Whether to remove noisy logs** | لم نقرر، والأفضل عدم الحذف العدواني |

---

## 7. Challenges
1. **Over-normalization:** لو حولنا كل الأرقام إلى `<*>`، ممكن نفقد معلومات تشخيصية.
   - مثال:
     `HTTP request failed with status 503`
     `HTTP request failed with status 404`
     دول مش بالضرورة نفس الحدث؛ فمينفعش نلغي الفرق بين `503` و`404`.
2. **Timestamp Inconsistency:** ممكن نلاقي:
   - Unix seconds.
   - Unix milliseconds.
   - ISO timestamps.
   - Timestamps بدون Timezone.
   أي خطأ هنا ممكن يفسد ترتيب الأحداث، وده خطر جدًا في RCA.
3. **Duplicate Logs:** تكرار Log ممكن يكون Noise، وممكن يكون دليل على Retry Storm أو Repeated Failure. لذلك مش كل Duplicate لازم يتحذف.
4. **Missing Fields:** ممكن Service ما تسجلش Request ID أو Severity. لازم نحتفظ بالـ Record ونوضح النقص.
5. **Template Drift:** شكل الـ Logs ممكن يتغير بمرور الوقت بسبب تحديثات التطبيق، وبالتالي الـ Normalization Rules نفسها ممكن تحتاج مراجعة.

---

## 8. My Suggestions
- استخدم Python + Polars للـ Processing.
- استخدم Pydantic للـ Schema Validation.
- استخدم `pytest` لاختبار الـ Edge Cases.
- احتفظ بـ Original وNormalized Messages.
- اجعل كل Normalization Rule قابلة للتعديل والاختبار.
- لا تعمل Delete لأي Log إلا لو عندنا سياسة واضحة ومبرر تجريبي.

**الهدف:** نجهز Logs موحدة، لكن من غير ما نضيع أي معلومة ممكن تكون مهمة في التشخيص.