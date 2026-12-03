"use strict";

const dashboard = JSON.parse(document.getElementById("dashboard-data").textContent);
const form = document.getElementById("prediction-form");
const resultSection = document.getElementById("results");
const formMessage = document.getElementById("form-message");
const submitButton = form.querySelector('button[type="submit"]');
let latestResult = null;

const chartColors = {
  teal: "#32a69a",
  tealSoft: "rgba(50,166,154,.15)",
  coral: "#ef8b7e",
  coralSoft: "rgba(239,139,126,.16)",
  purple: "#8b7ed1",
  blue: "#77a7c2",
  grid: "#edf1f2",
  text: "#89989f",
};

function chartOptions({ horizontal = false, stacked = false, legend = false } = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { intersect: false, mode: "index" },
    plugins: {
      legend: {
        display: legend,
        position: "bottom",
        labels: { usePointStyle: true, pointStyle: "circle", boxWidth: 7, boxHeight: 7, padding: 16, color: chartColors.text, font: { family: "DM Sans", size: 9 } },
      },
      tooltip: {
        backgroundColor: "#193d46",
        titleFont: { family: "DM Sans", size: 10 },
        bodyFont: { family: "DM Sans", size: 9 },
        padding: 9,
        cornerRadius: 6,
      },
    },
    scales: {
      x: {
        stacked,
        grid: { display: !horizontal, color: chartColors.grid, drawBorder: false },
        ticks: { color: chartColors.text, font: { family: "DM Sans", size: 8 }, maxRotation: 0 },
        border: { display: false },
      },
      y: {
        stacked,
        beginAtZero: true,
        grid: { display: horizontal, color: chartColors.grid, drawBorder: false },
        ticks: { color: chartColors.text, font: { family: "DM Sans", size: 8 }, precision: 0 },
        border: { display: false },
      },
    },
    indexAxis: horizontal ? "y" : "x",
  };
}

function renderCharts() {
  if (typeof Chart === "undefined") {
    document.querySelectorAll(".chart-canvas").forEach((container) => {
      const notice = document.createElement("p");
      notice.className = "chart-load-error";
      notice.textContent = "Charts could not load. Check the connection to the Chart.js CDN.";
      container.appendChild(notice);
    });
    return;
  }

  Chart.defaults.animation.duration = 650;
  Chart.defaults.color = chartColors.text;

  new Chart(document.getElementById("target-chart"), {
    type: "doughnut",
    data: {
      labels: ["Class 0 · no-disease label", "Class 1 · disease-present label"],
      datasets: [{ data: dashboard.target_counts, backgroundColor: [chartColors.teal, chartColors.coral], borderWidth: 0, hoverOffset: 6 }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: "76%",
      plugins: {
        legend: { display: false },
        tooltip: { backgroundColor: "#193d46", padding: 9, callbacks: { label: (context) => ` ${context.label}: ${context.raw} records (${dashboard.target_percentages[context.dataIndex]}%)` } },
      },
    },
  });

  new Chart(document.getElementById("age-chart"), {
    type: "bar",
    data: {
      labels: dashboard.age_groups.labels,
      datasets: [
        { label: "Class 0", data: dashboard.age_groups.class_0, backgroundColor: chartColors.teal, borderRadius: 4, maxBarThickness: 22 },
        { label: "Class 1", data: dashboard.age_groups.class_1, backgroundColor: chartColors.coral, borderRadius: 4, maxBarThickness: 22 },
      ],
    },
    options: chartOptions({ stacked: true, legend: true }),
  });

  new Chart(document.getElementById("source-chart"), {
    type: "bar",
    data: {
      labels: dashboard.sources.labels,
      datasets: [{ label: "Records", data: dashboard.sources.counts, backgroundColor: [chartColors.teal, chartColors.purple, chartColors.blue, chartColors.coral], borderRadius: 4, maxBarThickness: 32 }],
    },
    options: chartOptions(),
  });

  new Chart(document.getElementById("pain-chart"), {
    type: "bar",
    data: {
      labels: dashboard.chest_pain.labels,
      datasets: [{ label: "Records", data: dashboard.chest_pain.counts, backgroundColor: [chartColors.teal, chartColors.blue, chartColors.purple, chartColors.coral], borderRadius: 4, maxBarThickness: 38 }],
    },
    options: chartOptions(),
  });

  new Chart(document.getElementById("performance-chart"), {
    type: "bar",
    data: {
      labels: dashboard.metrics.map((row) => row.model),
      datasets: [
        { label: "Accuracy", data: dashboard.metrics.map((row) => row.accuracy * 100), backgroundColor: chartColors.teal, borderRadius: 3 },
        { label: "Precision", data: dashboard.metrics.map((row) => row.precision * 100), backgroundColor: chartColors.blue, borderRadius: 3 },
        { label: "Recall", data: dashboard.metrics.map((row) => row.recall * 100), backgroundColor: chartColors.purple, borderRadius: 3 },
        { label: "F1 score", data: dashboard.metrics.map((row) => row.f1 * 100), backgroundColor: chartColors.coral, borderRadius: 3 },
        { label: "ROC AUC", data: dashboard.metrics.map((row) => row.roc_auc * 100), backgroundColor: "#94b887", borderRadius: 3 },
      ],
    },
    options: {
      ...chartOptions({ legend: true }),
      scales: {
        ...chartOptions({ legend: true }).scales,
        y: { ...chartOptions({ legend: true }).scales.y, suggestedMax: 100, ticks: { ...chartOptions({ legend: true }).scales.y.ticks, callback: (value) => `${value}%` } },
      },
    },
  });
}

function showMessage(message) {
  formMessage.textContent = message;
  formMessage.hidden = false;
}

function setGauge(classId, score) {
  const gauge = document.getElementById(`gauge-${classId}`);
  const safeScore = Math.min(100, Math.max(0, score));
  gauge.style.setProperty("--score", `${safeScore * 3.6}deg`);
  document.getElementById(`score-${classId}`).textContent = `${safeScore.toFixed(1)}%`;
}

function showResult(result) {
  latestResult = result;
  resultSection.hidden = false;
  document.getElementById("result-label").textContent = result.prediction_label;
  document.getElementById("result-model").textContent = `Model: ${result.model} · class ${result.prediction}`;
  document.getElementById("result-mark").classList.toggle("class-one", result.prediction === 1);
  setGauge(0, result.class_scores_percent["0"]);
  setGauge(1, result.class_scores_percent["1"]);
  resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  formMessage.hidden = true;
  if (!form.reportValidity()) return;

  const values = Object.fromEntries(new FormData(form).entries());
  submitButton.disabled = true;
  submitButton.querySelector(".button-label").textContent = "Running model...";

  try {
    let response;
    try {
      response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json", "Accept": "application/json" },
        body: JSON.stringify(values),
      });
    } catch {
      throw new Error("Cannot reach the Flask prediction server. Run .venv\\Scripts\\python.exe app.py in the project folder, then open the Flask URL shown in the terminal (default: http://127.0.0.1:5000).");
    }
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || "The model could not process these inputs.");
    showResult(body);
  } catch (error) {
    showMessage(error.message || "Unable to connect to the prediction service. Please try again.");
  } finally {
    submitButton.disabled = false;
    submitButton.querySelector(".button-label").textContent = "Run model assessment";
  }
});

document.getElementById("download-report").addEventListener("click", () => {
  if (!latestResult) return;
  const headers = [...Object.keys(latestResult.inputs), "predicted_class", "prediction_label", "class_0_model_score_percent", "class_1_model_score_percent"];
  const values = [
    ...Object.values(latestResult.inputs),
    latestResult.prediction,
    latestResult.prediction_label,
    latestResult.class_scores_percent["0"].toFixed(2),
    latestResult.class_scores_percent["1"].toFixed(2),
  ];
  const csv = `${headers.join(",")}\r\n${values.map((value) => `"${String(value).replaceAll('"', '""')}"`).join(",")}\r\n`;
  const blobUrl = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = blobUrl;
  link.download = "cardiopredict_model_output.csv";
  link.click();
  URL.revokeObjectURL(blobUrl);
});

const sidebar = document.getElementById("sidebar");
const menuToggle = document.getElementById("menu-toggle");
const backdrop = document.getElementById("mobile-backdrop");

function setMenuOpen(isOpen) {
  sidebar.classList.toggle("is-open", isOpen);
  backdrop.classList.toggle("is-visible", isOpen);
  menuToggle.setAttribute("aria-expanded", String(isOpen));
}

menuToggle.addEventListener("click", () => setMenuOpen(!sidebar.classList.contains("is-open")));
backdrop.addEventListener("click", () => setMenuOpen(false));
sidebar.querySelectorAll(".nav-link").forEach((link) => link.addEventListener("click", () => setMenuOpen(false)));

renderCharts();
