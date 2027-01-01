(function () {
  var root = document.getElementById("mm-meteo-app");
  if (!root) return;
  var base = "https://" + ["raw", "githubusercontent", "com"].join(".") + "/progettoscienze/Mappameteo/main";
  var area = "italia";
  var rows = new Array();
  var picked = "";
  var img = document.getElementById("mm-map-img");
  var tbody = document.getElementById("mm-tbody");
  var status = document.getElementById("mm-status");
  var search = document.getElementById("mm-search");
  var dateInput = document.getElementById("mm-date");
  var csvLink = document.getElementById("mm-csv-link");
  var chartCard = document.getElementById("mm-chart-card");
  var chartTitle = document.getElementById("mm-chart-title");
  var chartWrap = document.getElementById("mm-chart-wrap");
  var chartNote = document.getElementById("mm-chart-note");

  function csvCell(v) {
    var s = String(v == null ? "" : v).replace(/"/g, '""');
    return '"' + s + '"';
  }

  function downloadStationCsv(stationId) {
    var sid = String(stationId || "");
    var series = rows
      .filter(function (r) { return String(r.id_stazione) === sid; })
      .sort(function (a, b) { return String(a.data || "").localeCompare(String(b.data || "")); });
    if (!series.length) return;

    var header = ["data", "id_stazione", "stazione", "lat", "lon", "tmin_c", "tmax_c"].join(",");
    var lines = [header];
    for (var i = 0; i < series.length; i++) {
      var r = series[i];
      lines.push([
        csvCell(r.data),
        csvCell(r.id_stazione),
        csvCell(r.stazione),
        csvCell(r.lat),
        csvCell(r.lon),
        csvCell(r.tmin_c),
        csvCell(r.tmax_c)
      ].join(","));
    }

    var safeName = String(series[series.length - 1].stazione || sid)
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_|_$/g, "");
    var blob = new Blob(["\uFEFF" + lines.join("\r\n")], { type: "text/csv;charset=utf-8;" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = "stazione_" + sid + (safeName ? "_" + safeName : "") + ".csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  var chartCsvBtn = document.getElementById("mm-chart-csv");
  if (chartCsvBtn) {
    chartCsvBtn.addEventListener("click", function () {
      if (picked) downloadStationCsv(picked);
    });
  }
    function setMap() {
    var name = area === "italia" ? "italia_temp.png" : "europa_temp.png";
    img.src = base + "/output/" + name + "?v=" + Date.now();
  }

  function node(tag, attrs, txt) {
    var el = document.createElementNS("http://w3.org", tag);
    var keys = Object.keys(attrs || {});
    for (var i = 0; i < keys.length; i++) {
      el.setAttribute(keys[i], String(attrs[keys[i]]));
    }
    if (txt !== undefined) el.textContent = txt;
    return el;
  }

  function showChart(id) {
    picked = String(id);
    var series = rows
      .filter(function (r) { return String(r.id_stazione) === picked; })
      .sort(function (a, b) { return String(a.data || "").localeCompare(String(b.data || "")); });
    if (!series.length) return;

    chartTitle.textContent = String(series[series.length - 1].stazione || picked) + " (" + picked + ")";
    chartCard.style.display = "block";

    var vals = new Array();
    for (var i = 0; i < series.length; i++) {
      vals.push(Number(series[i].tmin_c));
      vals.push(Number(series[i].tmax_c));
    }
    vals = vals.filter(Number.isFinite);
    var yMin = Math.floor((Math.min.apply(null, vals) - 2) / 2) * 2;
    var yMax = Math.ceil((Math.max.apply(null, vals) + 2) / 2) * 2;
    if (yMax <= yMin) yMax = yMin + 4;

    var w = Math.max(460, series.length * 46 + 76);
    var h = 230;
    var pL = 40;
    var pR = 18;
    var pT = 20;
    var pB = 38;
    var plotW = w - pL - pR;
    var plotH = h - pT - pB;

    function xAt(idx) {
      return series.length === 1 ? pL + plotW / 2 : pL + (idx / (series.length - 1)) * plotW;
    }
    function yAt(v) {
      return pT + ((yMax - v) / (yMax - yMin)) * plotH;
    }

    var svg = node("svg", { viewBox: "0 0 " + w + " " + h });
    svg.style.width = "100%";
    svg.style.minWidth = "420px";
    svg.style.height = "auto";
    svg.style.display = "block";

    for (var s = 0; s <= 4; s++) {
      var val = yMin + ((yMax - yMin) * s) / 4;
      var gy = yAt(val).toFixed(1);
      svg.appendChild(node("line", { x1: pL, y1: gy, x2: w - pR, y2: gy, stroke: "#e2e8f0", "stroke-width": 1 }));
      svg.appendChild(node("text", { x: pL - 5, y: Number(gy) + 4, "font-size": 10, fill: "#475569", "text-anchor": "end" }, val.toFixed(0) + "°"));
    }

    if (series.length > 1) {
      var minPts = series.map(function (r, idx) { return xAt(idx).toFixed(1) + "," + yAt(Number(r.tmin_c)).toFixed(1); }).join(" ");
      var maxPts = series.map(function (r, idx) { return xAt(idx).toFixed(1) + "," + yAt(Number(r.tmax_c)).toFixed(1); }).join(" ");
      svg.appendChild(node("polyline", { fill: "none", stroke: "#0369a1", "stroke-width": 2, points: minPts }));
      svg.appendChild(node("polyline", { fill: "none", stroke: "#b91c1c", "stroke-width": 2, points: maxPts }));
    }

    var every = Math.max(1, Math.ceil(series.length / 8));
    for (var j = 0; j < series.length; j++) {
      var rec = series[j];
      var x = xAt(j).toFixed(1);
      var ym = yAt(Number(rec.tmin_c));
      var yx = yAt(Number(rec.tmax_c));
      svg.appendChild(node("circle", { cx: x, cy: ym.toFixed(1), r: 4, fill: "#0369a1" }));
      svg.appendChild(node("circle", { cx: x, cy: yx.toFixed(1), r: 4, fill: "#b91c1c" }));
      svg.appendChild(node("text", { x: x, y: (ym + 14).toFixed(1), "font-size": 9.5, fill: "#0369a1", "text-anchor": "middle" }, Number(rec.tmin_c).toFixed(1) + "°"));
      svg.appendChild(node("text", { x: x, y: (yx - 7).toFixed(1), "font-size": 9.5, fill: "#b91c1c", "text-anchor": "middle" }, Number(rec.tmax_c).toFixed(1) + "°"));
      if (j % every === 0 || j === series.length - 1) {
        svg.appendChild(node("text", { x: x, y: h - 12, "font-size": 9.5, fill: "#475569", "text-anchor": "middle" }, String(rec.data || "").slice(5)));
      }
    }

    chartWrap.innerHTML = "";
    chartWrap.appendChild(svg);
    chartNote.textContent = series.length === 1
      ? "1 giorno archiviato (" + series[0].data + ")."
      : "Giorni archiviati: " + series.length + " (" + series[0].data + " - " + series[series.length - 1].data + ").";
  }

  function render() {
    var q = search.value.trim().toLowerCase();
    var d = dateInput.value;
    var filtered = rows
      .filter(function (r) { return !d || r.data === d; })
      .filter(function (r) {
        if (!q) return true;
        return String(r.stazione || "").toLowerCase().indexOf(q) !== -1 ||
          String(r.id_stazione || "").toLowerCase().indexOf(q) !== -1;
      })
      .sort(function (a, b) {
        return String(b.data || "").localeCompare(String(a.data || "")) ||
          String(a.stazione || "").localeCompare(String(b.stazione || ""));
      });

    tbody.innerHTML = "";
    var visible = filtered.slice(0, 150);
    for (var i = 0; i < visible.length; i++) {
      (function (r) {
        var sid = String(r.id_stazione || "");
        var tr = document.createElement("tr");
        tr.style.borderBottom = "1px solid #f1f5f9";
        tr.style.cursor = "pointer";
        if (sid === picked) tr.style.background = "#eff6ff";
        tr.addEventListener("click", function () {
          showChart(sid);
          render();
        });

        var vals = new Array(
          String(r.data || "").slice(5),
          String(r.stazione || sid),
          Number(r.tmin_c).toFixed(1) + "°",
          Number(r.tmax_c).toFixed(1) + "°"
        );
        var colors = new Array("#334155", "#0f172a", "#0369a1", "#b91c1c");
        for (var c = 0; c < vals.length; c++) {
          var td = document.createElement("td");
          td.style.padding = "6px";
          td.style.color = colors[c];
          if (c === 1) td.style.fontWeight = "600";
          td.textContent = vals[c];
          tr.appendChild(td);
        }
                var tdCsv = document.createElement("td");
        tdCsv.style.padding = "6px";
        var btnCsv = document.createElement("button");
        btnCsv.type = "button";
        btnCsv.textContent = "CSV";
        btnCsv.style.padding = "2px 6px";
        btnCsv.style.border = "1px solid #0284c7";
        btnCsv.style.background = "#fff";
        btnCsv.style.color = "#0284c7";
        btnCsv.style.borderRadius = "4px";
        btnCsv.style.cursor = "pointer";
        btnCsv.style.fontSize = "0.72rem";
        btnCsv.addEventListener("click", function (ev) {
          ev.stopPropagation();
          downloadStationCsv(sid);
        });
        tdCsv.appendChild(btnCsv);
        tr.appendChild(tdCsv);

        tbody.appendChild(tr);
      })(visible[i]);
    }
    status.textContent = "Record: " + filtered.length + " (mostrati " + visible.length + ")";
  }

  function load() {
    status.textContent = "Caricamento archivio…";
    csvLink.href = base + "/archivio/estremi_giornalieri.csv?v=" + Date.now();
    fetch(base + "/archivio/estremi_giornalieri.json?v=" + Date.now())
      .then(function (res) {
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.json();
      })
      .then(function (data) {
        rows = Array.isArray(data) ? data : new Array();
        render();
        if (picked) showChart(picked);
      })
      .catch(function (err) {
        status.textContent = "Errore archivio: " + err.message;
      });
  }

  document.getElementById("mm-chart-close").addEventListener("click", function () {
    picked = "";
    chartCard.style.display = "none";
    render();
  });

  var tabs = root.querySelectorAll(".mm-tab");
  for (var t = 0; t < tabs.length; t++) {
    (function (btn) {
      btn.addEventListener("click", function () {
        area = btn.getAttribute("data-map");
        for (var k = 0; k < tabs.length; k++) {
          var on = tabs[k] === btn;
          tabs[k].style.background = on ? "#0f172a" : "#f8fafc";
          tabs[k].style.color = on ? "#fff" : "#0f172a";
          tabs[k].style.borderColor = on ? "#0f172a" : "#cbd5e1";
        }
        setMap();
      });
    })(tabs[t]);
  }

  document.getElementById("mm-refresh").addEventListener("click", function () {
    setMap();
    load();
  });
  search.addEventListener("input", render);
  dateInput.addEventListener("change", render);

  setMap();
  load();
})();

