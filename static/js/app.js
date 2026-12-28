/* AI Model Data Poisoning Detection — Shared Frontend Interactivity */

document.addEventListener("DOMContentLoaded", () => {
  // Mobile sidebar toggle
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("sidebarBackdrop");
  const toggleBtn = document.getElementById("sidebarToggle");

  if (toggleBtn && sidebar && backdrop) {
    const closeSidebar = () => {
      sidebar.classList.remove("open");
      backdrop.classList.remove("show");
    };
    toggleBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      backdrop.classList.toggle("show");
    });
    backdrop.addEventListener("click", closeSidebar);
  }

  // Drag-and-drop CSV upload zone
  const dropzone = document.getElementById("csvDropzone");
  const fileInput = document.getElementById("dataset_file");
  const fileInfo = document.getElementById("selectedFileInfo");

  if (dropzone && fileInput) {
    const updateFileLabel = (files) => {
      if (!files || !files.length || !fileInfo) return;
      const f = files[0];
      const kb = (f.size / 1024).toFixed(1);
      fileInfo.innerHTML = `<i class="bi bi-file-earmark-spreadsheet text-cyan me-1"></i><strong>${escapeHtml(f.name)}</strong> (${kb} KB)`;
      fileInfo.classList.remove("d-none");
    };

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer && e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        updateFileLabel(e.dataTransfer.files);
      }
    });
    fileInput.addEventListener("change", () => updateFileLabel(fileInput.files));
  }

  // Select-all checkboxes on results review table
  const selectAllBox = document.getElementById("selectAllRecords");
  if (selectAllBox) {
    selectAllBox.addEventListener("change", () => {
      document.querySelectorAll(".record-checkbox").forEach((cb) => {
        cb.checked = selectAllBox.checked;
      });
    });
  }

  // Chart.js global dark-theme defaults
  if (typeof Chart !== "undefined") {
    Chart.defaults.color = "#9bb1d0";
    Chart.defaults.borderColor = "rgba(56, 189, 248, 0.12)";
    Chart.defaults.font.family = '"Inter", "Segoe UI", system-ui, sans-serif';
  }
});

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showLoadingOnSubmit(formId, btnId, loadingText) {
  const form = document.getElementById(formId);
  const btn = document.getElementById(btnId);
  if (!form || !btn) return;
  form.addEventListener("submit", () => {
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner-border spinner-border-sm me-2" role="status"></span>${loadingText}`;
  });
}
