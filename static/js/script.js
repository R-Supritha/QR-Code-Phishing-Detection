/* QR Shield — script.js */

document.addEventListener('DOMContentLoaded', () => {

  const dropZone   = document.getElementById('dropZone');
  const fileInput  = document.getElementById('fileInput');
  const dropContent = document.getElementById('dropContent');
  const dropPreview = document.getElementById('dropPreview');
  const previewImg  = document.getElementById('previewImg');
  const previewName = document.getElementById('previewName');
  const previewSize = document.getElementById('previewSize');
  const analyzeBtn  = document.getElementById('analyzeBtn');
  const changeBtn   = document.getElementById('changeBtn');
  const uploadForm  = document.getElementById('uploadForm');
  const btnLoader   = document.getElementById('btnLoader');

  if (!dropZone) return; // Not on index page

  // ── Format bytes ──────────────────────────────────────
  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
  }

  // ── Show file preview ──────────────────────────────────
  function showPreview(file) {
    if (!file || !file.type.startsWith('image/')) return;

    const url = URL.createObjectURL(file);
    previewImg.src = url;
    previewName.textContent = file.name;
    previewSize.textContent = formatBytes(file.size);

    dropContent.style.display = 'none';
    dropPreview.style.display = 'flex';
    analyzeBtn.disabled = false;
  }

  // ── Reset to empty state ───────────────────────────────
  function resetDropzone() {
    dropContent.style.display = '';
    dropPreview.style.display = 'none';
    analyzeBtn.disabled = true;
    fileInput.value = '';
    previewImg.src = '';
  }

  // ── File input change ──────────────────────────────────
  fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) showPreview(file);
  });

  // ── Change file button ─────────────────────────────────
  if (changeBtn) {
    changeBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      resetDropzone();
      fileInput.click();
    });
  }

  // ── Drag & drop ────────────────────────────────────────
  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });

  dropZone.addEventListener('dragleave', (e) => {
    if (!dropZone.contains(e.relatedTarget)) {
      dropZone.classList.remove('dragover');
    }
  });

  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file) {
      // Assign to the file input via DataTransfer
      const dt = new DataTransfer();
      dt.items.add(file);
      fileInput.files = dt.files;
      showPreview(file);
    }
  });

  // ── Form submit — show loader ──────────────────────────
  if (uploadForm) {
    uploadForm.addEventListener('submit', (e) => {
      if (!fileInput.files || !fileInput.files[0]) {
        e.preventDefault();
        return;
      }
      // Show loading state
      analyzeBtn.querySelector('.btn-text').style.display = 'none';
      analyzeBtn.querySelector('.btn-arrow').style.display = 'none';
      btnLoader.style.display = 'inline-flex';
      analyzeBtn.disabled = true;
    });
  }

});