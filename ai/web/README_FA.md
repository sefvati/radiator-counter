# ماژول استنتاج مرورگری رادیاتورشمار

فایل `radiator-inference.js` یک آداپتور مستقل برای اجرای مدل ONNX در مرورگر است. این ماژول برای خروجی تشخیص YOLO26 با تنظیم `nms=False` نوشته شده است.

## قرارداد مدل

- ورودی: تصویر RGB با قالب NCHW، نوع float32 و بازه 0 تا 1، اندازه ثابت 640×640.
- پیش‌پردازش: letterbox با رنگ خاکستری RGB(114,114,114).
- خروجی مورد انتظار: `[1, max_det, 6]` با ستون‌های `x1,y1,x2,y2,confidence,class_id`.
- کلاس مورد استفاده: `0 = radiator`.
- مختصات خروجی در فضای ورودی مدل هستند و آداپتور آن‌ها را به مختصات تصویر اصلی بازمی‌گرداند.

این قرارداد با خروجی مستند YOLO26 و export دارای `nms=False` مطابقت دارد؛ برای مدل‌های دیگر یا YOLO11 ممکن است decoder متفاوت لازم باشد.

## نمونه استفاده

کتابخانه ONNX Runtime Web را در صفحه بارگذاری کنید، سپس:

```js
import { RadiatorOnnxDetector } from "./radiator-inference.js";

const detector = new RadiatorOnnxDetector({
  ort: ort,
  modelUrl: "./ai/artifacts/radiator_detector.onnx",
  confidenceThreshold: 0.35,
  inputSize: 640
});

await detector.load();
const detections = await detector.detect(videoElement);
console.log(detections);
```

## محدودیت و وضعیت ادغام

- این ماژول فقط تشخیص فریم را انجام می‌دهد؛ ردیابی بین فریم‌ها و شمارش عبور از خط در آن وجود ندارد.
- هنوز به `app.js` و صفحه منتشرشده متصل نشده است.
- مدل آموزش‌دیده اختصاصی در مخزن موجود نیست؛ بنابراین اجرای inference واقعی و تطبیق خروجی با مدل رادیاتور هنوز انجام نشده است.
- عملکرد WebGL/WASM، حافظه، دما و FPS باید روی Redmi Note 13 آزمایش شود.
- برای محصول نهایی، مجوز Ultralytics و شرایط انتشار مدل نیز باید پیش از توزیع بررسی شود.

## ردیابی و شمارش خطی\n\nفایل `line-counter.js` یک tracker پایه بر اساس نزدیک‌ترین مرکز باکس و شمارنده عبور از خط مجازی فراهم می‌کند. نمونه شمارش هر track را فقط یک بار انجام می‌دهد و جهت عبور قابل تنظیم است. این الگوریتم برای آزمایش اولیه نوار نقاله است؛ در تراکم بالا، انسداد طولانی، تغییر ناگهانی سرعت یا جابه‌جایی ID ممکن است خطا کند و جایگزین tracker پیشرفته یا آزمون میدانی نیست.\n\nآزمون‌ها:\n\n```bash\nnode --test ai/web/radiator-inference.test.mjs\nnode --test ai/web/line-counter.test.mjs\n```\n\n## اجرای آزمون واحد decoder

از Node.js با پشتیبانی ES Modules:

```bash
node --test ai/web/radiator-inference.test.mjs
```
