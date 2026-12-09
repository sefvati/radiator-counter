/* YOLOv8 ONNX browser inference scaffold.
 * Expected model: single-class radiator detector exported at 640x640,
 * output [1,5,N] or [1,N,5] with xywh + confidence.
 * This module does not include trained weights.
 */
(() => {
  const $ = id => document.getElementById(id);
  let session = null;
  let inputName = null;
  const SIZE = 640;

  function status(message, kind = "") {
    const el = $("aiStatus");
    if (el) { el.textContent = message; el.dataset.kind = kind; }
  }

  function drawBoxes(canvas, detections) {
    const ctx = canvas.getContext("2d");
    ctx.lineWidth = Math.max(2, canvas.width / 240);
    ctx.font = `bold ${Math.max(14, canvas.width / 35)}px Tahoma`;
    detections.forEach((d, i) => {
      const x = d.x * canvas.width, y = d.y * canvas.height;
      const w = d.w * canvas.width, h = d.h * canvas.height;
      ctx.strokeStyle = "#00e0a4";
      ctx.strokeRect(x, y, w, h);
      const label = `رادیاتور ${Math.round(d.score * 100)}٪`;
      const tw = ctx.measureText(label).width + 12;
      ctx.fillStyle = "#00a879";
      ctx.fillRect(x, Math.max(0, y - 28), tw, 26);
      ctx.fillStyle = "#06251d";
      ctx.fillText(label, x + 6, Math.max(18, y - 9));
    });
  }

  function iou(a, b) {
    const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
    const x2 = Math.min(a.x + a.w, b.x + b.w);
    const y2 = Math.min(a.y + a.h, b.y + b.h);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    return inter / (a.w * a.h + b.w * b.h - inter + 1e-8);
  }

  function nms(items, threshold = 0.45) {
    const sorted = items.slice().sort((a,b) => b.score - a.score);
    const kept = [];
    while (sorted.length) {
      const best = sorted.shift();
      kept.push(best);
      for (let i = sorted.length - 1; i >= 0; i--) {
        if (iou(best, sorted[i]) > threshold) sorted.splice(i, 1);
      }
    }
    return kept;
  }

  function parseOutput(tensor, originalW, originalH, scoreThreshold) {
    const dims = tensor.dims;
    const data = tensor.data;
    let rows, features, transposed;
    if (dims.length === 3 && dims[1] === 5) {
      features = 5; rows = dims[2]; transposed = true;
    } else if (dims.length === 3 && dims[2] === 5) {
      features = 5; rows = dims[1]; transposed = false;
    } else {
      throw new Error("ساختار خروجی مدل پشتیبانی نمی‌شود؛ مدل باید YOLO تک‌کلاسه با ۵ ویژگی خروجی باشد.");
    }
    const get = (r, c) => transposed ? data[c * rows + r] : data[r * features + c];
    const scale = Math.min(SIZE / originalW, SIZE / originalH);
    const padX = (SIZE - originalW * scale) / 2;
    const padY = (SIZE - originalH * scale) / 2;
    const found = [];
    for (let r = 0; r < rows; r++) {
      const score = get(r, 4);
      if (!Number.isFinite(score) || score < scoreThreshold) continue;
      const cx = get(r,0), cy = get(r,1), bw = get(r,2), bh = get(r,3);
      const left = (cx - bw/2 - padX) / scale;
      const top = (cy - bh/2 - padY) / scale;
      const right = (cx + bw/2 - padX) / scale;
      const bottom = (cy + bh/2 - padY) / scale;
      const x1 = Math.max(0, Math.min(originalW, left));
      const y1 = Math.max(0, Math.min(originalH, top));
      const x2 = Math.max(0, Math.min(originalW, right));
      const y2 = Math.max(0, Math.min(originalH, bottom));
      if (x2 > x1 && y2 > y1) found.push({
        x:x1/originalW, y:y1/originalH, w:(x2-x1)/originalW, h:(y2-y1)/originalH, score
      });
    }
    return nms(found);
  }

  async function loadModel(file) {
    if (!window.ort) throw new Error("کتابخانه ONNX Runtime بارگذاری نشده است.");
    status("در حال بارگذاری مدل…");
    const bytes = await file.arrayBuffer();
    session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all"
    });
    inputName = session.inputNames[0];
    status("مدل بارگذاری شد. دوربین را روشن و یک فریم را تحلیل کنید.", "ok");
    $("analyzeFrame").disabled = false;
  }

  async function analyze(video) {
    if (!session) throw new Error("ابتدا فایل مدل ONNX را انتخاب کنید.");
    if (!video.videoWidth) throw new Error("دوربین هنوز آماده نیست.");
    const w = video.videoWidth, h = video.videoHeight;
    const scale = Math.min(SIZE / w, SIZE / h);
    const rw = Math.round(w * scale), rh = Math.round(h * scale);
    const canvas = document.createElement("canvas");
    canvas.width = SIZE; canvas.height = SIZE;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "rgb(114,114,114)";
    ctx.fillRect(0,0,SIZE,SIZE);
    const px = Math.floor((SIZE-rw)/2), py = Math.floor((SIZE-rh)/2);
    ctx.drawImage(video,px,py,rw,rh);
    const image = ctx.getImageData(0,0,SIZE,SIZE).data;
    const chw = new Float32Array(3*SIZE*SIZE);
    for (let i=0,p=0; i<image.length; i+=4,p++) {
      chw[p] = image[i]/255;
      chw[SIZE*SIZE+p] = image[i+1]/255;
      chw[2*SIZE*SIZE+p] = image[i+2]/255;
    }
    const input = new ort.Tensor("float32",chw,[1,3,SIZE,SIZE]);
    const result = await session.run({[inputName]:input});
    const output = result[session.outputNames[0]];
    const threshold = Number($("aiConfidence").value || 0.35);
    const detections = parseOutput(output,w,h,threshold);
    const view = $("aiPreview");
    view.width = w; view.height = h;
    const vctx = view.getContext("2d");
    vctx.drawImage(video,0,0,w,h);
    drawBoxes(view,detections);
    $("aiDetectionCount").textContent = detections.length.toLocaleString("fa-IR");
    status(`تحلیل فریم تمام شد: ${detections.length} رادیاتور در همین فریم شناسایی شد.`, "ok");
  }

  window.addEventListener("DOMContentLoaded", () => {
    $("aiModelFile").addEventListener("change", async e => {
      const file = e.target.files[0];
      if (!file) return;
      try { await loadModel(file); }
      catch (err) { status("خطا در بارگذاری مدل: " + err.message, "error"); }
    });
    $("analyzeFrame").addEventListener("click", async () => {
      try {
        $("analyzeFrame").disabled = true;
        await analyze($("video"));
      } catch (err) { status("خطا در تحلیل: " + err.message, "error"); }
      finally { $("analyzeFrame").disabled = !session; }
    });
  });
})();
