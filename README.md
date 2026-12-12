# Train QR Simulation

محاكاة قائمة على الأحداث المنفصلة باستخدام **SimPy** لمقارنة أنظمة الحجز والبوابات التقليدية مقابل نظام **QR** عبر سياسات تشغيل متعددة.

## سير العمل على GitHub
* الفروع المحمية: `main` و`develop` (لا يتم الدفع المباشر عليهما).
* يتم تنفيذ كل مهمة في فرع منفصل متفرع من `develop` باسم: `feature/<name>-<module>` ثم فتح **Pull Request** إلى `develop`.

## قواعد العشوائية (CRN) والعقود الموحدة
* **توليد الأرقام العشوائية:** يُستخدم `numpy.random.default_rng(seed)` فقط لضمان قابلية التكرار التامة (Common Random Numbers) عند استخدام نفس الـ `seed`.
* **نقطة الدخول الرئيسية:** `run_simulation(config, seed)` وتُرجع `(pax_df, train_df, monitor)`.
* **أعمدة `pax_df`:** `group_id`, `size`, `desired_time`, `pref_train`, `final_train`, `station_arrival`, `start_service`, `end_service`, `wait_time`, `shift_min`, `missed_flag`, `notified`, `status`.
* **أعمدة `train_df`:** `train_id`, `dep`, `seats`, `booked`, `boarded`, `standing`, `load_factor`, `empty_seats`, `denied`.

## التثبيت والتشغيل
```bash
pip install -r requirements.txt
python -m pytest -v
