const form = document.getElementById("predict-form");
const fieldsContainer = document.getElementById("feature-fields");
const submitBtn = document.getElementById("submit-btn");
const resetBtn = document.getElementById("reset-btn");
const resultContent = document.getElementById("result-content");
const statusBadge = document.getElementById("status-badge");
const requestIdEl = document.getElementById("request-id");

let schema = null;

function setStatus(state, label) {
  statusBadge.className = `status-badge ${state}`;
  statusBadge.textContent = label;
}

function renderError(message) {
  resultContent.innerHTML = `<div class="error-box">${escapeHtml(message)}</div>`;
  setStatus("error", "error");
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function buildFields(features) {
  fieldsContainer.innerHTML = "";
  features.forEach((feature) => {
    const wrapper = document.createElement("div");
    wrapper.className = "field";

    const label = document.createElement("label");
    label.setAttribute("for", feature.name);
    label.textContent = feature.label;

    let input;
    if (feature.type === "categorical" && feature.options) {
      input = document.createElement("select");
      input.id = feature.name;
      input.name = feature.name;
      input.required = true;
      
      feature.options.forEach((opt) => {
        const option = document.createElement("option");
        option.value = opt;
        option.textContent = opt;
        if (opt === feature.default) {
          option.selected = true;
        }
        input.appendChild(option);
      });
    } else {
      input = document.createElement("input");
      input.id = feature.name;
      input.name = feature.name;
      input.type = "number";
      input.min = feature.min;
      input.max = feature.max;
      input.step = feature.step ?? 1;
      input.value = feature.default;
      input.required = true;
    }

    wrapper.append(label, input);
    fieldsContainer.appendChild(wrapper);
  });
}

async function loadSchema() {
  try {
    const response = await fetch("/api/v1/schema");
    if (!response.ok) {
      throw new Error("Schema could not be loaded.");
    }
    schema = await response.json();
    buildFields(schema.features);
    submitBtn.disabled = false;
  } catch (error) {
    fieldsContainer.innerHTML = `<p class="loading-text">${escapeHtml(error.message)}</p>`;
    renderError("Unable to initialize scanner. Refresh the page.");
  }
}

function collectFeatures() {
  const features = {};
  schema.features.forEach((feature) => {
    const input = document.getElementById(feature.name);
    if (feature.type === "categorical") {
      features[feature.name] = input.value;
    } else {
      features[feature.name] = Number(input.value);
    }
  });
  return features;
}


function renderResult(data) {
  const riskClass = data.prediction.class_name.toLowerCase();
  const confidencePct = (data.prediction.confidence * 100).toFixed(1);

  const probItems = Object.entries(data.probabilities)
    .map(([label, value]) => {
      const pct = (value * 100).toFixed(1);
      return `
        <li class="prob-item">
          <span>${escapeHtml(label)}</span>
          <div class="prob-track"><div class="prob-fill" style="width:${pct}%"></div></div>
          <span>${pct}%</span>
        </li>
      `;
    })
    .join("");

  resultContent.innerHTML = `
    <div class="result-card">
      <div>
        <p class="loading-text">predicted_risk</p>
        <p class="risk-label ${riskClass}">${escapeHtml(data.prediction.class_name)}</p>
      </div>
      <div>
        <p class="loading-text">confidence ${confidencePct}%</p>
        <div class="confidence-bar">
          <div class="confidence-fill" style="width:${confidencePct}%"></div>
        </div>
      </div>
      <ul class="prob-list">${probItems}</ul>
    </div>
  `;

  requestIdEl.textContent = `request: ${data.request_id}`;
  setStatus("success", "complete");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!schema) return;

  setStatus("running", "running");
  submitBtn.disabled = true;
  resultContent.innerHTML = `<p class="loading-text">Analyzing vector...</p>`;

  try {
    const response = await fetch("/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features: collectFeatures() }),
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || payload.error || "Prediction failed.");
    }

    renderResult(payload);
  } catch (error) {
    renderError(error.message);
  } finally {
    submitBtn.disabled = false;
  }
});

resetBtn.addEventListener("click", () => {
  if (!schema) return;
  schema.features.forEach((feature) => {
    const input = document.getElementById(feature.name);
    input.value = feature.default;
  });
  resultContent.innerHTML = `
    <div class="placeholder">
      <span class="cursor" aria-hidden="true">_</span>
      <p>Submit employee metrics to generate layoff risk prediction.</p>
    </div>
  `;
  requestIdEl.textContent = "request: —";
  setStatus("idle", "idle");
});

loadSchema();
