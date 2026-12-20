/**
 * RoadShield AI – Nearby Hazard Alerts & Proximity Radar
 */
document.addEventListener("DOMContentLoaded", function () {
  const latInput = document.getElementById("alertLat");
  const lngInput = document.getElementById("alertLng");
  const radiusSelect = document.getElementById("alertRadius");
  const gpsBtn = document.getElementById("useGpsAlertBtn");
  const demoLocBtn = document.getElementById("useDemoLocBtn");
  const checkBtn = document.getElementById("checkAlertsBtn");
  const resultsEl = document.getElementById("alertsResults");
  const summaryEl = document.getElementById("alertsSummary");
  const mapEl = document.getElementById("alertsMap");

  if (!latInput || !resultsEl) return;

  let map = null;
  let layerGroup = null;
  if (mapEl && typeof L !== "undefined") {
    map = L.map("alertsMap").setView([12.9716, 77.5946], 14);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(map);
    layerGroup = L.layerGroup().addTo(map);
  }

  const colors = { low: "#22d3ee", medium: "#f59e0b", high: "#f97316", critical: "#ef4444" };

  async function scanNearby() {
    const lat = parseFloat(latInput.value);
    const lng = parseFloat(lngInput.value);
    const radius = parseFloat(radiusSelect.value || "1500");

    if (isNaN(lat) || isNaN(lng)) {
      resultsEl.innerHTML = `<div class="alert alert-warning">Enter valid coordinates or click <strong>Use My GPS</strong> / <strong>Demo Location</strong>.</div>`;
      return;
    }

    resultsEl.innerHTML = `<div class="text-center py-4 text-info"><div class="spinner-border spinner-border-sm me-2"></div>Scanning reported hazards within ${window.formatDistance(radius)}...</div>`;

    try {
      const resp = await fetch(`/api/alerts/nearby?lat=${lat}&lng=${lng}&radius=${radius}`);
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || "Unable to fetch nearby alerts.");

      if (summaryEl) {
        summaryEl.innerHTML = `
          <div class="col-4"><div class="rs-card text-center py-3"><div class="rs-stat-value text-info">${data.total_nearby}</div><div class="rs-stat-label">Nearby</div></div></div>
          <div class="col-4"><div class="rs-card text-center py-3"><div class="rs-stat-value text-danger">${data.urgent_count}</div><div class="rs-stat-label">Urgent</div></div></div>
          <div class="col-4"><div class="rs-card text-center py-3"><div class="rs-stat-value text-warning">${data.warning_count}</div><div class="rs-stat-label">Warnings</div></div></div>`;
      }

      if (map && layerGroup) {
        layerGroup.clearLayers();
        L.circle([lat, lng], {
          radius: data.radius_m,
          color: "#22d3ee",
          fillColor: "#22d3ee",
          fillOpacity: 0.08,
          weight: 1.5,
        }).addTo(layerGroup);
        L.circleMarker([lat, lng], {
          radius: 9,
          color: "#ffffff",
          weight: 3,
          fillColor: "#22d3ee",
          fillOpacity: 1,
        }).bindPopup("<strong>Selected Location</strong>").addTo(layerGroup);

        data.alerts.forEach((h) => {
          L.circleMarker([h.latitude, h.longitude], {
            radius: h.alert_level === "urgent" ? 10 : 8,
            color: "#061024",
            weight: 2,
            fillColor: colors[h.severity] || "#22d3ee",
            fillOpacity: 0.95,
          })
            .bindPopup(`<strong>${window.escapeHtml(h.title)}</strong><br>${window.formatDistance(h.distance_m)} away<br><a href="/reports/${h.id}">Details</a>`)
            .addTo(layerGroup);
        });
        map.setView([lat, lng], radius <= 1000 ? 15 : radius <= 3000 ? 14 : 13);
      }

      if (data.alerts.length === 0) {
        resultsEl.innerHTML = `
          <div class="rs-card text-center py-4">
            <i class="bi bi-check2-circle fs-1 text-info mb-2 d-block"></i>
            <h6 class="fw-bold">No Reported Hazards Within ${window.formatDistance(data.radius_m)}</h6>
            <p class="small text-secondary mb-0">
              Remember: zero reported hazards does <strong>NOT</strong> guarantee the road is free of danger.
              Stay alert and ride or walk carefully.
            </p>
          </div>`;
        return;
      }

      resultsEl.innerHTML = data.alerts
        .map((a) => {
          const levelBadge =
            a.alert_level === "urgent"
              ? `<span class="badge bg-danger text-uppercase">Urgent Warning</span>`
              : a.alert_level === "warning"
              ? `<span class="badge bg-warning text-dark text-uppercase">Warning</span>`
              : `<span class="badge bg-info text-dark text-uppercase">Caution</span>`;
          return `
            <div class="rs-alert-item ${window.escapeHtml(a.alert_level)} mb-3 fade-in-up">
              <div class="d-flex flex-wrap justify-content-between align-items-start gap-2 mb-2">
                <div>
                  ${levelBadge}
                  <span class="badge badge-severity-${window.escapeHtml(a.severity)} ms-1">${window.escapeHtml(a.severity_label)}</span>
                  <span class="badge badge-status-${window.escapeHtml(a.status)} ms-1">${window.escapeHtml(a.status_label)}</span>
                </div>
                <span class="fw-bold text-info"><i class="bi bi-signpost-split me-1"></i>${window.formatDistance(a.distance_m)}</span>
              </div>
              <h6 class="fw-bold mb-1">${window.escapeHtml(a.title)}</h6>
              <p class="small text-light opacity-75 mb-2">${window.escapeHtml(a.advisory)}</p>
              <div class="d-flex flex-wrap justify-content-between align-items-center small text-secondary gap-2">
                <span><i class="bi bi-geo-alt me-1"></i>${window.escapeHtml(a.address_hint || `${a.latitude.toFixed(4)}, ${a.longitude.toFixed(4)}`)}</span>
                <a href="/reports/${a.id}" class="btn btn-outline-cyan btn-sm">Inspect Report</a>
              </div>
            </div>`;
        })
        .join("");
    } catch (err) {
      resultsEl.innerHTML = `<div class="alert alert-danger">${window.escapeHtml(err.message)}</div>`;
    }
  }

  if (gpsBtn) {
    gpsBtn.addEventListener("click", () => {
      if (!navigator.geolocation) {
        alert("Geolocation is not supported in this browser.");
        return;
      }
      gpsBtn.disabled = true;
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          latInput.value = pos.coords.latitude.toFixed(6);
          lngInput.value = pos.coords.longitude.toFixed(6);
          gpsBtn.disabled = false;
          scanNearby();
        },
        () => {
          alert("Location permission denied or unavailable. Try the Demo Location button or enter coordinates.");
          gpsBtn.disabled = false;
        },
        { enableHighAccuracy: true, timeout: 10000 }
      );
    });
  }

  if (demoLocBtn) {
    demoLocBtn.addEventListener("click", () => {
      latInput.value = "12.971600";
      lngInput.value = "77.594600";
      scanNearby();
    });
  }

  if (checkBtn) checkBtn.addEventListener("click", scanNearby);
  if (radiusSelect) radiusSelect.addEventListener("change", scanNearby);

  // Auto-run once on page load with default Bengaluru demo center so user sees alerts right away
  scanNearby();
});
