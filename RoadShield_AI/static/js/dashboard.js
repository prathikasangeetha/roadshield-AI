/**
 * RoadShield AI – Dashboard Chart.js Visualizations
 */
document.addEventListener("DOMContentLoaded", function () {
  const statsNode = document.getElementById("dashboardStatsJson");
  if (!statsNode || typeof Chart === "undefined") return;

  const stats = JSON.parse(statsNode.textContent);

  Chart.defaults.color = "#93a8cb";
  Chart.defaults.borderColor = "rgba(147, 168, 203, 0.14)";
  Chart.defaults.font.family = '"Inter", system-ui, sans-serif';

  // Hazard Category Bar Chart
  const catCtx = document.getElementById("categoryChart");
  if (catCtx) {
    new Chart(catCtx, {
      type: "bar",
      data: {
        labels: ["Potholes", "Road Debris", "Waterlogging", "Damaged Road"],
        datasets: [
          {
            label: "Active Reports",
            data: [
              stats.by_category.pothole || 0,
              stats.by_category.debris || 0,
              stats.by_category.waterlogging || 0,
              stats.by_category.damaged_road || 0,
            ],
            backgroundColor: [
              "rgba(239, 68, 68, 0.78)",
              "rgba(245, 158, 11, 0.78)",
              "rgba(34, 211, 238, 0.8)",
              "rgba(249, 115, 22, 0.78)",
            ],
            borderColor: ["#ef4444", "#f59e0b", "#22d3ee", "#f97316"],
            borderWidth: 1.5,
            borderRadius: 10,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
        },
        scales: {
          y: {
            beginAtZero: true,
            ticks: { precision: 0 },
          },
          x: {
            grid: { display: false },
          },
        },
      },
    });
  }

  // Severity Doughnut Chart
  const sevCtx = document.getElementById("severityChart");
  if (sevCtx) {
    new Chart(sevCtx, {
      type: "doughnut",
      data: {
        labels: ["Low", "Medium", "High", "Critical"],
        datasets: [
          {
            data: [
              stats.by_severity.low || 0,
              stats.by_severity.medium || 0,
              stats.by_severity.high || 0,
              stats.by_severity.critical || 0,
            ],
            backgroundColor: ["#22d3ee", "#f59e0b", "#f97316", "#ef4444"],
            borderColor: "#0f1d3d",
            borderWidth: 3,
            hoverOffset: 8,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "66%",
        plugins: {
          legend: {
            position: "bottom",
            labels: { padding: 14, usePointStyle: true },
          },
        },
      },
    });
  }
});
