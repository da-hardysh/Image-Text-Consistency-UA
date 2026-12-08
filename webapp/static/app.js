// Small progressive enhancements: drag & drop, preview, examples, status polling, loading indicator.
(function () {
  "use strict";

  var MAX_BYTES = 10 * 1024 * 1024;
  var ALLOWED = ["image/jpeg", "image/png", "image/webp"];

  function $(sel, root) { return (root || document).querySelector(sel); }
  function $all(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }

  // ---------------------------------------------------------------- model status (check page)
  var status = $("#status");
  function pollStatus() {
    if (!status || !window.fetch) return;
    fetch("/status", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (s) {
        status.dataset.state = s.state;
        var label = s.message;
        if (s.state === "ready" && s.mode_uk) label += " · " + s.mode_uk;
        $(".status-label", status).textContent = label;
        status.title = s.error || "";
        if (s.state === "loading" || s.state === "idle") setTimeout(pollStatus, 1500);
      })
      .catch(function () { setTimeout(pollStatus, 5000); });
  }
  if (status && status.dataset.state !== "error" && status.dataset.state !== "ready") pollStatus();

  // ---------------------------------------------------------------- loading indicator
  function setLoading(form) {
    document.body.classList.add("is-loading");
    var btn = $("button[type=submit]", form);
    if (!btn) return;
    btn.setAttribute("aria-busy", "true");
    var label = $(".btn-label", btn);
    if (label) {
      if (!label.dataset.orig) label.dataset.orig = label.textContent;
      label.textContent = "Перевіряємо…";
    }
  }
  // Restore buttons when the page is shown again from the back/forward cache.
  window.addEventListener("pageshow", function (e) {
    if (!e.persisted) return;
    document.body.classList.remove("is-loading");
    $all("[aria-busy=true]").forEach(function (b) {
      var label = $(".btn-label", b);
      if (label && label.dataset.orig) label.textContent = label.dataset.orig;
      b.removeAttribute("aria-busy");
    });
  });

  // Same rule as the server: mostly Cyrillic letters and none of the Russian-only ones.
  function languageError(value) {
    var letters = value.match(/\p{L}/gu) || [];
    var cyrillic = value.match(/[А-Яа-яІіЇїЄєҐґЁёЪъЫыЭэ]/g) || [];
    if (!letters.length || cyrillic.length / letters.length < 0.6) return "Опис має бути українською мовою (кирилицею).";
    if (/[ЁёЪъЫыЭэ]/.test(value)) return "Схоже, опис не українською: літер ё, ъ, ы, э в українській немає.";
    return "";
  }

  $all("form.js-quick-check").forEach(function (form) {
    form.addEventListener("submit", function (e) {
      var field = $("textarea[name=text]", form);
      var problem = field ? languageError(field.value) : "";
      if (problem) {
        e.preventDefault();
        field.setCustomValidity(problem);
        field.reportValidity();
        field.addEventListener("input", function () { field.setCustomValidity(""); }, { once: true });
        return;
      }
      setLoading(form);
    });
  });

  // ---------------------------------------------------------------- main form
  var form = $("#check-form");
  if (!form) return;
  var dropzone = $("#dropzone");
  var input = $("#image-input");
  var preview = $("#preview");
  var clearBtn = $("#clear-image");
  var exampleInput = $("#example-input");
  var fileName = $("#file-name");
  var text = $("#text-input");
  var counter = $("#char-count");
  var formError = $("#form-error");
  var objectUrl = null;

  function showError(msg) {
    formError.textContent = msg;
    formError.hidden = !msg;
  }

  function showPreview(src, name, note) {
    if (objectUrl && src !== objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
    preview.src = src;
    preview.hidden = false;
    clearBtn.hidden = false;
    dropzone.classList.add("has-image");
    dropzone.setAttribute("aria-describedby", "file-name");
    dropzone.title = "Натисніть або перетягніть інше фото, щоб замінити";
    fileName.textContent = "";
    var strong = document.createElement("b");
    strong.textContent = name || "";
    fileName.appendChild(strong);
    if (note) {
      var small = document.createElement("span");
      small.className = "drop-note";
      small.textContent = note;
      fileName.appendChild(small);
    }
    fileName.title = (name || "") + (note ? " — " + note : "");
  }

  function clearImage() {
    if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
    input.value = "";
    exampleInput.value = "";
    preview.removeAttribute("src");
    preview.hidden = true;
    clearBtn.hidden = true;
    dropzone.classList.remove("has-image");
    dropzone.setAttribute("aria-describedby", "dropzone-hint");
    dropzone.removeAttribute("title");
    fileName.textContent = "";
    fileName.title = "";
    delete form.dataset.exampleText;
  }

  function acceptFile(file) {
    if (!file) return false;
    if (ALLOWED.indexOf(file.type) === -1) {
      showError("Непідтримуваний тип файлу. Виберіть зображення JPG, PNG або WebP.");
      return false;
    }
    if (file.size > MAX_BYTES) {
      showError("Файл завеликий: максимум 10 МБ.");
      return false;
    }
    showError("");
    exampleInput.value = "";
    objectUrl = URL.createObjectURL(file);
    var size = file.size < 1024 * 1024 ? Math.max(1, Math.round(file.size / 1024)) + " КБ"
      : (file.size / 1024 / 1024).toFixed(1).replace(".", ",") + " МБ";
    showPreview(objectUrl, file.name + " · " + size);
    return true;
  }

  dropzone.addEventListener("click", function (e) {
    if (e.target === input) return;
    input.click();
  });
  dropzone.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); }
  });
  input.addEventListener("change", function () {
    if (input.files && input.files[0] && !acceptFile(input.files[0])) input.value = "";
  });
  clearBtn.addEventListener("click", function (e) { e.stopPropagation(); clearImage(); dropzone.focus(); });

  ["dragenter", "dragover"].forEach(function (type) {
    dropzone.addEventListener(type, function (e) { e.preventDefault(); dropzone.classList.add("is-over"); });
  });
  ["dragleave", "dragend", "drop"].forEach(function (type) {
    dropzone.addEventListener(type, function () { dropzone.classList.remove("is-over"); });
  });
  dropzone.addEventListener("drop", function (e) {
    e.preventDefault();
    var file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (!file || !acceptFile(file)) return;
    try {  // put the dropped file into the real <input> so a plain form POST carries it
      var dt = new DataTransfer();
      dt.items.add(file);
      input.files = dt.files;
    } catch (err) {
      showError("Ваш браузер не підтримує перетягування — натисніть, щоб вибрати файл.");
      clearImage();
    }
  });
  // Pasting an image from the clipboard also works.
  document.addEventListener("paste", function (e) {
    var item = e.clipboardData && Array.prototype.find.call(e.clipboardData.items, function (it) {
      return it.kind === "file" && ALLOWED.indexOf(it.type) !== -1;
    });
    if (!item) return;
    var file = item.getAsFile();
    if (!acceptFile(file)) return;
    try { var dt = new DataTransfer(); dt.items.add(file); input.files = dt.files; } catch (err) { /* ignore */ }
  });

  function updateCounter() { counter.textContent = text.value.length + " / " + text.maxLength; }
  // The example's note describes its own description only (the result page drops it for an edited text too).
  function updateExampleNote() {
    var note = $(".drop-note", fileName);
    if (note) note.hidden = text.value.trim() !== (form.dataset.exampleText || "");
  }
  text.addEventListener("input", function () {
    updateCounter();
    updateExampleNote();
    if (text.value.trim()) showError("");
  });
  updateCounter();

  $all(".js-use-example").forEach(function (btn) {
    btn.addEventListener("click", function () {
      clearImage();
      exampleInput.value = btn.dataset.example;
      showPreview(btn.dataset.src, "Приклад: " + btn.dataset.title, btn.dataset.note);
      text.value = btn.dataset.text;
      form.dataset.exampleText = btn.dataset.text.trim();
      updateCounter();
      showError("");
      form.scrollIntoView({ behavior: "smooth", block: "start" });
      text.focus({ preventScroll: true });
    });
  });

  form.addEventListener("submit", function (e) {
    var hasImage = (input.files && input.files.length) || exampleInput.value;
    if (!hasImage) { e.preventDefault(); showError("Додайте зображення або виберіть один із прикладів."); return; }
    if (!text.value.trim()) { e.preventDefault(); showError("Введіть опис зображення українською мовою."); text.focus(); return; }
    var problem = languageError(text.value);
    if (problem) { e.preventDefault(); showError(problem); text.focus(); return; }
    setLoading(form);
  });
})();

// Link each highlighted word of the description (in the conclusion card) with its explanation (hover).
(function () {
  "use strict";
  var scope = document.querySelector(".findings");
  if (!scope) return;
  var marked = Array.prototype.slice.call(document.querySelectorAll(".desc-marked [data-ref], .finding-list [data-ref]"));
  function toggle(ref, on) {
    marked.forEach(function (el) {
      if (el.getAttribute("data-ref") === ref) el.classList.toggle("is-hot", on);
    });
  }
  marked.forEach(function (el) {
    var ref = el.getAttribute("data-ref");
    el.addEventListener("mouseenter", function () { toggle(ref, true); });
    el.addEventListener("mouseleave", function () { toggle(ref, false); });
  });
})();

// Burger menu: the drawer stays closed until the user opens it.
(function () {
  "use strict";
  var btn = document.getElementById("menu-toggle");
  var drawer = document.getElementById("drawer");
  var overlay = document.getElementById("drawer-overlay");
  var closeBtn = document.getElementById("menu-close");
  if (!btn || !drawer) return;
  function set(open) {
    document.body.classList.toggle("drawer-open", open);
    btn.setAttribute("aria-expanded", open ? "true" : "false");
    drawer.setAttribute("aria-hidden", open ? "false" : "true");
    if (overlay) overlay.hidden = !open;
    if (open) { var first = drawer.querySelector("a, button"); if (first) first.focus(); } else { btn.focus(); }
  }
  btn.addEventListener("click", function () { set(!document.body.classList.contains("drawer-open")); });
  if (closeBtn) closeBtn.addEventListener("click", function () { set(false); });
  if (overlay) overlay.addEventListener("click", function () { set(false); });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && document.body.classList.contains("drawer-open")) set(false);
  });
})();
