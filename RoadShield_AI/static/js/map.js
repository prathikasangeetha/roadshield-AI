/**
 * RoadShield AI – Interactive Leaflet.js Hazard Map
 */
document.addEventListener("DOMContentLoaded", function () {
  const mapEl = document.getElementById("hazardMap");
  if (!mapEl || typeof L === "undefined") return;

  const DEFAULT_CENTER = [12.9716, 77.5946]; // Bengaluru demo area
  const map = L.map("hazardMap").setView(DEFAULT_CENTER, 14);

  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  }).addTo(map);

  const markerLayer = L.layerGroup().addTo(map);
  let userMarker = null;

  const colors = {
    low: "#22d3ee",
    medium: "#f59e0b",
    high: "#f97316",
    critical: "#ef4444",
  };

  function makeIcon(severity) {
    const color = colors[severity] || "#22d3ee";
    const cls = severity === "critical" ? "hazard-pin critical" : "hazard-pin";
    return L.divIcon({
      className: "rs-div-icon",
      html: `<div class="${cls}" style="background:${color};"></div>`,
      iconSize: [24, 24],
      iconAnchor: [12, 12],
      popupAnchor: [0, -14],
    });
  }

  async function loadHazards() {
    const cat = document.getElementById("filterCategory")?.value || "all";
    const sev = document.getElementById("filterSeverity")?.value || "all";
    const status = document.getElementById("filterStatus")?.value || "active";
    const countEl = document.getElementById("mapResultCount");

    const params = new URLSearchParams({ category: cat, severity: sev, status });
    try {
      const resp = await fetch(`/api/hazards?${params.toString()}`);
      const data = await resp.json();
      if (!data.ok) return;

      markerLayer.clearLayers();
      const bounds = [];

      data.hazards.forEach((h) => {
        const marker = L.marker([h.latitude, h.longitude], { icon: makeIcon(h.severity) });
        const imgHtml = h.annotated_image_url || h.original_image_url
          ? `<img src="${window.escapeHtml(h.annotated_image_url || h.original_image_url)}" style="width:100%;max-height:110px;object-fit:cover;border-radius:8px;margin-bottom:8px;">`
          : "";

        marker.bindPopup(`
          <div style="min-width:220px;">
            ${imgHtml}
            <div class="fw-bold mb-1">${window.escapeHtml(h.title)}</div>
            <div class="small mb-2">
              <span class="badge badge-severity-${window.escapeHtml(h.severity)} me-1">${window.escapeHtml(h.severity_label)}</span>
              <span class="badge badge-status-${window.escapeHtml(h.status)}">${window.escapeHtml(h.status_label)}</span>
            </div>
            <div class="small text-secondary mb-2">
              <div><strong>Type:</strong> ${window.escapeHtml(h.category_label)}</div>
              <div><strong>Area:</strong> ${window.escapeHtml(h.address_hint || "See coordinates")}</div>
              <div><strong>GPS:</strong> ${h.latitude.toFixed(5)}, ${h.longitude.toFixed(5)}</div>
            </div>
            <a href="/reports/${h.id}" class="btn btn-cyan btn-sm w-100">View Full Details</a>
          </div>
        `);
        marker.addTo(markerLayer);
        bounds.push([h.latitude, h.longitude]);
      });

      if (countEl) countEl.textContent = data.count;
      if (bounds.length > 0 && !userMarker) {
        map.fitBounds(bounds, { padding: [40, 40], maxZoom: 15 });
      }
    } catch (err) {
      console.error("Failed to load hazards:", err);
    }
  }

  // Filter events
  ["filterCategory", "filterSeverity", "filterStatus"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", loadHazards);
  });

  // Locate Me button
  const locateBtn = document.getElementById("mapLocateBtn");
  if (locateBtn) {
    locateBtn.addEventListener("click", () => {
      if (!navigator.geolocation) {
        alert("Geolocation is not supported by your browser.");
        return;
      }
      locateBtn.disabled = true;
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          const lat = pos.coords.latitude;
          const lng = pos.coords.longitude;
          if (userMarker) map.removeLayer(userMarker);
          userMarker = L.circleMarker([lat, lng], {
            radius: 10,
            color: "#ffffff",
            weight: 3,
            fillColor: "#22d3ee",
            fillOpacity: 0.95,
          })
            .addTo(map)
            .bindPopup("<strong>Your Current Location</strong>")
            .openPopup();
          map.setView([lat, lng], 15);
          locateBtn.disabled = false;
        },
        () => {
          alert("Could not retrieve GPS location. Please allow location permission in your browser.");
          locateBtn.disabled = false;
        },
        { enableHighAccuracy: true, timeout: 10000 }
      );
    });
  }

  loadHazards();
});
