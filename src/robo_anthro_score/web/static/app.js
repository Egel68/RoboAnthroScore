(function () {
  "use strict";
  var form = document.getElementById("analyze-form");
  var input = document.getElementById("photo");
  var preview = document.getElementById("preview");
  var waiting = document.getElementById("waiting");
  var button = document.getElementById("submit");
  var errorBox = document.getElementById("error");
  var resultBox = document.getElementById("result");
  var previewUrl = null;
  var busy = false;

  function clearPreview() {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    preview.hidden = true;
    preview.removeAttribute("src");
  }

  input.addEventListener("change", function () {
    clearPreview();
    if (!input.files || input.files.length === 0) { return; }
    var file = input.files[0];
    if (file.type !== "image/png" && file.type !== "image/jpeg") { return; }
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
    errorBox.innerHTML = "";
  });

  function renderError(title, message) {
    errorBox.innerHTML =
      '<div class="error" role="alert">' +
      '<p class="error-title">' + title + "</p>" +
      '<p class="error-message">' + message + "</p>" +
      '<p class="error-hint">Проверьте файл и доступность локальных сервисов, затем повторите анализ.</p>' +
      "</div>";
  }

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    if (busy) { return; }
    if (!input.files || input.files.length === 0) { return; }
    busy = true;
    button.disabled = true;
    waiting.hidden = false;
    errorBox.innerHTML = "";
    resultBox.innerHTML = "";
    fetch("/analyze", { method: "POST", body: new FormData(form) })
      .then(function (response) {
        return response.text().then(function (text) {
          return { ok: response.ok, text: text };
        });
      })
      .then(function (outcome) {
        if (outcome.ok) {
          resultBox.innerHTML = outcome.text;
        } else {
          errorBox.innerHTML = outcome.text;
        }
      })
      .catch(function () {
        renderError("Сеть недоступна.", "Не удалось связаться с UI-сервисом. Повторите попытку.");
      })
      .finally(function () {
        busy = false;
        button.disabled = false;
        waiting.hidden = true;
      });
  });
})();