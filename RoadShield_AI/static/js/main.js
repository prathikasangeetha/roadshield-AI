/**
 * RoadShield AI – Shared UI Helpers
 */
(function () {
  "use strict";

  // Read CSRF token embedded in base template meta tag
  window.getCsrfToken = function () {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") : "";
  };

  // Safe HTML escaper for popup/list rendering
  window.escapeHtml = function (str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  };

  // Mobile sidebar drawer toggle
  document.addEventListener("DOMContentLoaded", function () {
    const sidebar = document.getElementById("rsSidebar");
    const toggleBtn = document.getElementById("sidebarToggle");
    const overlay = document.getElementById("sidebarOverlay");

    if (sidebar && toggleBtn && overlay) {
      const closeSidebar = () => {
        sidebar.classList.remove("open");
        overlay.classList.remove("show");
      };
      toggleBtn.addEventListener("click", () => {
        sidebar.classList.toggle("open");
        overlay.classList.toggle("show");
      });
      overlay.addEventListener("click", closeSidebar);
    }

    // Auto-dismiss transient info/success alerts after 6 seconds
    document.querySelectorAll(".alert[data-autohide='true']").forEach((el) => {
      setTimeout(() => {
        const bsAlert = bootstrap.Alert.getOrCreateInstance(el);
        bsAlert.close();
      }, 6000);
    });
  });

  // Format meters cleanly
  window.formatDistance = function (meters) {
    if (meters == null || isNaN(meters)) return "—";
    return meters < 1000
      ? `${Math.round(meters)} m`
      : `${(meters / 1000).toFixed(2)} km`;
  };
})();
