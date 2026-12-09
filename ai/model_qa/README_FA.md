# کنترل کیفیت مدل ONNX — رادیاتورشمار

این ابزارها پیش از اتصال مدل به برنامه موبایل، ساختار و اجرای آن را بررسی می‌کنند.

## نصب
`pip install -r ai/model_qa/requirements.txt`

## اجرا
```bash
python ai/model_qa/inspect_model.py path/to/best.onnx
python ai/model_qa/benchmark_model.py path/to/best.onnx --runs 100
python ai/model_qa/validate_predictions.py path/to/best.onnx path/to/images
```

## ابزارها
- **inspect_model.py**: بررسی صحت فایل ONNX و نمایش ورودی/خروجی و ابعاد tensor.
- **benchmark_model.py**: سنجش latency خام روی CPU رایانه و محاسبه FPS تقریبی.
- **validate_predictions.py**: اجرای مدل روی تصاویر و ثبت shape، بازه مقادیر و سلامت عددی خروجی‌ها.

## معیار پذیرش
1. مدل باید با ONNX checker و ONNX Runtime بارگذاری شود.
2. ورودی باید با preprocessing برنامه منطبق باشد (RGB، float32، NCHW و بازه 0..1؛ اندازه واقعی از metadata بررسی شود).
3. خروجی‌ها باید finite و با decoder برنامه سازگار باشند.
4. دقت باید با دیتاست دارای bounding box معتبر و معیارهایی مانند precision، recall و mAP ارزیابی شود.
5. latency و پایداری باید روی Redmi Note 13 نیز اندازه‌گیری شود.

**محدودیت:** این ابزارها مدل آموزش نمی‌دهند و گزارش tensor یا benchmark مصنوعی، دقت تشخیص را ثابت نمی‌کند. benchmark رایانه نیز معادل سرعت گوشی نیست.


## ممیزی دیتاست پیش از آموزش
ابتدا دیتاست YOLO را با ابزار زیر بررسی کنید:
```bash
python ai/model_qa/audit_dataset.py ./dataset --classes 1
```
راهنمای برچسب‌گذاری و ساختار دیتاست در `ai/DATASET_GUIDE_FA.md` قرار دارد.


### آزمون خودکار ممیزی دیتاست
برای اجرای آزمون‌های واحد ابزار ممیزی (بدون نیاز به دیتاست واقعی):

```bash
python -m pip install Pillow
python -m compileall -q ai
python -m unittest ai.model_qa.test_audit_dataset -v
```

این آزمون‌ها فایل برچسب معتبر و تصویر منفی، مختصات غیرمعتبر مانند `NaN`، کلاس نامعتبر، فایل برچسب مفقود و تصویر تکراری بین train و val را بررسی می‌کنند. همین بررسی‌ها در GitHub Actions نیز به‌صورت خودکار اجرا می‌شوند.
