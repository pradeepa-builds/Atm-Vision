/**
 * ATM Vision — Frontend Interactions
 * Handles drag-and-drop upload preview, client-side validation,
 * processing overlay, annotated/original frame toggle, history filtering, and lightbox.
 */

(function () {
  "use strict";

  const ALLOWED_EXTENSIONS = ["mp4", "avi", "mov", "mkv", "m4v"];

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
    const value = bytes / Math.pow(1024, idx);
    return `${value.toFixed(idx === 0 ? 0 : 2)} ${units[idx]}`;
  }

  function getFileExtension(filename) {
    const parts = (filename || "").split(".");
    return parts.length > 1 ? parts.pop().toLowerCase() : "";
  }

  // ------------------------------------------------------------------
  // Upload Page Logic
  // ------------------------------------------------------------------
  const uploadForm = document.getElementById("analyseForm");
  if (uploadForm) {
    const dropzone = document.getElementById("videoDropzone");
    const fileInput = document.getElementById("video_file");
    const browseBtn = document.getElementById("browseFileBtn");
    const filePreview = document.getElementById("selectedFilePreview");
    const fileNameEl = document.getElementById("selectedFileName");
    const fileSizeEl = document.getElementById("selectedFileSize");
    const clientErrorBox = document.getElementById("clientErrorBox");
    const processingOverlay = document.getElementById("processingOverlay");
    const maxUploadMb = Number(uploadForm.dataset.maxUploadMb || "250");

    function showClientError(msg) {
      if (!clientErrorBox) return;
      clientErrorBox.textContent = msg;
      clientErrorBox.classList.remove("hidden");
    }

    function clearClientError() {
      if (!clientErrorBox) return;
      clientErrorBox.textContent = "";
      clientErrorBox.classList.add("hidden");
    }

    function validateAndDisplayFile(file) {
      clearClientError();
      if (!file) {
        if (filePreview) filePreview.classList.add("hidden");
        return false;
      }

      const ext = getFileExtension(file.name);
      if (!ALLOWED_EXTENSIONS.includes(ext)) {
        showClientError(
          `Unsupported file format (.${ext || "unknown"}). Allowed formats: ${ALLOWED_EXTENSIONS.map((e) => e.toUpperCase()).join(", ")}.`
        );
        if (filePreview) filePreview.classList.add("hidden");
        return false;
      }

      if (file.size === 0) {
        showClientError("The selected file is empty (0 bytes). Please choose a valid video.");
        if (filePreview) filePreview.classList.add("hidden");
        return false;
      }

      if (file.size > maxUploadMb * 1024 * 1024) {
        showClientError(`File size exceeds the ${maxUploadMb} MB upload limit.`);
        if (filePreview) filePreview.classList.add("hidden");
        return false;
      }

      if (filePreview && fileNameEl && fileSizeEl) {
        fileNameEl.textContent = file.name;
        fileSizeEl.textContent = formatBytes(file.size);
        filePreview.classList.remove("hidden");
      }
      return true;
    }

    if (browseBtn && fileInput) {
      browseBtn.addEventListener("click", function (e) {
        e.stopPropagation();
        fileInput.click();
      });
    }

    if (dropzone && fileInput) {
      dropzone.addEventListener("click", function () {
        fileInput.click();
      });

      dropzone.addEventListener("dragover", function (e) {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });

      dropzone.addEventListener("dragleave", function () {
        dropzone.classList.remove("dragover");
      });

      dropzone.addEventListener("drop", function (e) {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
          fileInput.files = e.dataTransfer.files;
          validateAndDisplayFile(e.dataTransfer.files[0]);
        }
      });

      fileInput.addEventListener("change", function () {
        const file = fileInput.files && fileInput.files[0];
        validateAndDisplayFile(file);
      });
    }

    uploadForm.addEventListener("submit", function (e) {
      clearClientError();
      const atmIdInput = document.getElementById("atm_id");
      const atmId = atmIdInput ? atmIdInput.value.trim() : "";
      if (!atmId) {
        e.preventDefault();
        showClientError("Please enter an ATM ID or location identifier.");
        if (atmIdInput) atmIdInput.focus();
        return;
      }

      const file = fileInput && fileInput.files ? fileInput.files[0] : null;
      if (!file) {
        e.preventDefault();
        showClientError("Please upload an ATM CCTV video file before starting analysis.");
        return;
      }

      if (!validateAndDisplayFile(file)) {
        e.preventDefault();
        return;
      }

      if (processingOverlay) {
        processingOverlay.classList.remove("hidden");
      }
    });
  }

  // ------------------------------------------------------------------
  // Results Page: Annotated vs Original Toggle & Lightbox
  // ------------------------------------------------------------------
  const modeToggleButtons = document.querySelectorAll("[data-frame-mode]");
  if (modeToggleButtons.length > 0) {
    modeToggleButtons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        const mode = btn.getAttribute("data-frame-mode");
        modeToggleButtons.forEach((b) => {
          b.classList.toggle("btn-primary", b === btn);
          b.classList.toggle("btn-secondary", b !== btn);
        });

        document.querySelectorAll(".candidate-frame-img").forEach(function (img) {
          const nextSrc =
            mode === "original"
              ? img.getAttribute("data-original-src")
              : img.getAttribute("data-annotated-src");
          if (nextSrc) {
            img.setAttribute("src", nextSrc);
          }
        });
      });
    });
  }

  const lightboxModal = document.getElementById("frameLightbox");
  const lightboxImg = document.getElementById("lightboxImage");
  const lightboxTitle = document.getElementById("lightboxTitle");
  const lightboxClose = document.getElementById("lightboxClose");

  if (lightboxModal && lightboxImg) {
    document.querySelectorAll(".candidate-media").forEach(function (mediaEl) {
      mediaEl.addEventListener("click", function () {
        const img = mediaEl.querySelector("img");
        if (!img) return;
        lightboxImg.setAttribute("src", img.getAttribute("src") || "");
        if (lightboxTitle) {
          lightboxTitle.textContent = mediaEl.getAttribute("data-caption") || "Candidate Frame";
        }
        lightboxModal.classList.remove("hidden");
      });
    });

    if (lightboxClose) {
      lightboxClose.addEventListener("click", function () {
        lightboxModal.classList.add("hidden");
      });
    }

    lightboxModal.addEventListener("click", function (e) {
      if (e.target === lightboxModal) {
        lightboxModal.classList.add("hidden");
      }
    });
  }

  // ------------------------------------------------------------------
  // History Page: Quick Search Filter
  // ------------------------------------------------------------------
  const historySearch = document.getElementById("historySearchInput");
  if (historySearch) {
    historySearch.addEventListener("input", function () {
      const q = historySearch.value.trim().toLowerCase();
      document.querySelectorAll(".history-row").forEach(function (row) {
        const text = (row.textContent || "").toLowerCase();
        row.style.display = text.includes(q) ? "" : "none";
      });
    });
  }
})();
