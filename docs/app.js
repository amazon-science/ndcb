/* NDCB project page behaviour. Renders window.NDCB_DATA (built by
   scripts/build_site_data.py) into a sortable leaderboard with a summary view
   and a by-domain view. No network calls — the data is inlined in data.js. */
(function () {
  "use strict";
  var D = window.NDCB_DATA;
  if (!D) return;

  // --- formatting that matches src/ndcb/leaderboard.py:fmt ---
  function fmt(v, places, signed) {
    if (v == null || isNaN(v)) return "—";
    if (places == null) places = 2;
    if (signed == null) signed = true;
    var t = Number(v).toFixed(places);
    if (signed && t[0] !== "-") t = "+" + t;
    return t;
  }
  function ci(pair) {
    if (!pair) return "—";
    return "[" + fmt(pair[0]) + ", " + fmt(pair[1]) + "]";
  }
  // split "GPT-OSS 120B (Bedrock, max_tokens=2000)" -> {name, detail}
  function splitLabel(s) {
    var i = s.indexOf(" (");
    if (i < 0) return { name: s, detail: "" };
    return { name: s.slice(0, i), detail: s.slice(i + 2).replace(/\)$/, "") };
  }

  // --- diverging bar: centre = 0, blue right (+), orange left (-) ---
  function bar(v, width) {
    var mag = Math.min(Math.abs(v || 0), 1) * 100;
    var neg = v < 0 ? mag : 0, pos = v > 0 ? mag : 0;
    var w = width ? ' style="width:' + width + 'px"' : "";
    return (
      '<div class="nds-bar"' + w + ">" +
      '<div class="nds-half neg"><div class="fill" style="width:' + neg + '%"></div></div>' +
      '<div class="nds-half pos"><div class="fill" style="width:' + pos + '%"></div></div>' +
      "</div>"
    );
  }

  // --- state ---
  var state = {
    set: "paper",
    view: "summary",
    sort: { key: "avg_NDS", dir: -1 },
  };

  var SUMMARY_COLS = [
    { key: "model", label: "Model", num: false },
    { key: "avg_NDS", label: "Avg. NDS", num: true },
    { key: "avg_NDS_ci", label: "95% CI", num: false, nosort: true },
    { key: "avg_NER", label: "Avg. NER", num: true },
    { key: "avg_NLR", label: "Avg. NLR", num: true },
    { key: "profile", label: "Profile", num: false },
    { key: "n", label: "n", num: true },
  ];

  function rows() {
    return (D[state.set] || []).slice();
  }

  function sortRows(list) {
    var k = state.sort.key, dir = state.sort.dir;
    list.sort(function (a, b) {
      var av, bv;
      if (k === "model") { av = a.model.toLowerCase(); bv = b.model.toLowerCase(); }
      else if (k === "profile") { av = a.profile; bv = b.profile; }
      else if (k.indexOf("dom:") === 0) { var d = k.slice(4); av = a.per_domain[d]; bv = b.per_domain[d]; }
      else { av = a[k]; bv = b[k]; }
      if (av == null) return 1;
      if (bv == null) return -1;
      if (av < bv) return -1 * dir;
      if (av > bv) return 1 * dir;
      return 0;
    });
    return list;
  }

  function headerCell(key, label, num) {
    var arrow = "";
    if (state.sort.key === key) arrow = ' <span class="arrow">' + (state.sort.dir < 0 ? "▼" : "▲") + "</span>";
    return '<th class="' + (num ? "num" : "") + '" data-key="' + key + '">' + label + arrow + "</th>";
  }

  function modelCell(r) {
    var p = splitLabel(r.model);
    var warn = r.paper_comparable ? "" : ' <span class="warn" title="Partial run — not comparable to full rows">⚠️</span>';
    var detail = p.detail ? '<div class="detail">' + p.detail + "</div>" : "";
    return '<td class="model-cell"><div class="name">' + p.name + warn + "</div>" + detail + "</td>";
  }

  function renderSummary() {
    var thead = SUMMARY_COLS.map(function (c) {
      return headerCell(c.key, c.label, c.num);
    }).join("");
    var list = sortRows(rows());
    var body = list.map(function (r) {
      var cls = r.avg_NDS >= 0 ? "p" : "n";
      var tip = "NDS " + fmt(r.avg_NDS) + " " + ci(r.avg_NDS_ci) +
        " | NER " + fmt(r.avg_NER, 2, false) + " | NLR " + fmt(r.avg_NLR, 2, false);
      return "<tr>" +
        modelCell(r) +
        '<td class="num"><span class="nds-num ' + cls + '">' + fmt(r.avg_NDS) + "</span>" +
          '<span class="tipable" data-tip="' + encodeURIComponent(splitLabel(r.model).name + "\n" + tip) + '">' + bar(r.avg_NDS) + "</span></td>" +
        '<td class="num">' + ci(r.avg_NDS_ci) + "</td>" +
        '<td class="num">' + fmt(r.avg_NER, 2, false) + "</td>" +
        '<td class="num">' + fmt(r.avg_NLR, 2, false) + "</td>" +
        "<td><span class=\"profile-badge\">" + r.profile + "</span></td>" +
        '<td class="num">' + (r.n == null ? "—" : r.n) + "</td>" +
        "</tr>";
    }).join("");
    return { head: "<tr>" + thead + "</tr>", body: body };
  }

  function renderDomain() {
    var cols = D.domains;
    var thead = headerCell("model", "Model", false) +
      cols.map(function (d) { return headerCell("dom:" + d, D.domainLabels[d], true); }).join("") +
      headerCell("avg_NDS", "Avg.", true);
    var list = sortRows(rows());
    var body = list.map(function (r) {
      var cells = cols.map(function (d) {
        var v = r.per_domain[d];
        if (v == null) return '<td class="num">—</td>';
        var cls = v >= 0 ? "p" : "n";
        var tip = encodeURIComponent(splitLabel(r.model).name + "\n" + D.domainLabels[d] + " · NDS " + fmt(v));
        return '<td class="num"><span class="nds-num ' + cls + '" style="font-size:.82rem">' + fmt(v) + "</span>" +
          '<span class="tipable" data-tip="' + tip + '">' + bar(v, 62) + "</span></td>";
      }).join("");
      var acls = r.avg_NDS >= 0 ? "p" : "n";
      return "<tr>" + modelCell(r) + cells +
        '<td class="num"><span class="nds-num ' + acls + '">' + fmt(r.avg_NDS) + "</span></td></tr>";
    }).join("");
    return { head: "<tr>" + thead + "</tr>", body: body };
  }

  function render() {
    var out = state.view === "domain" ? renderDomain() : renderSummary();
    var table = document.getElementById("lb-table");
    table.querySelector("thead").innerHTML = out.head;
    table.querySelector("tbody").innerHTML = out.body;

    // note
    var n = (D.paper || []).length;
    document.getElementById("lb-note").textContent =
      n + " models from the publication, frozen as published · generated " + D.generated + ".";

    document.getElementById("lb-legend").hidden = false;

    // wire sortable headers
    Array.prototype.forEach.call(table.querySelectorAll("thead th[data-key]"), function (th) {
      var key = th.getAttribute("data-key");
      if (key === "avg_NDS_ci") return;
      th.addEventListener("click", function () {
        if (state.sort.key === key) state.sort.dir *= -1;
        else state.sort = { key: key, dir: (key === "model" || key === "profile") ? 1 : -1 };
        render();
      });
    });
  }

  // --- segmented controls ---
  function wireSeg(id, prop, onchange) {
    var seg = document.getElementById(id);
    seg.addEventListener("click", function (e) {
      var b = e.target.closest("button");
      if (!b) return;
      Array.prototype.forEach.call(seg.querySelectorAll("button"), function (x) {
        x.setAttribute("aria-pressed", String(x === b));
      });
      state[prop] = b.getAttribute("data-" + (prop === "set" ? "set" : "view"));
      if (onchange) onchange();
      render();
    });
  }
  wireSeg("seg-view", "view", function () {
    state.sort = { key: "avg_NDS", dir: -1 };
  });

  // --- tooltip ---
  var tip = document.getElementById("tip");
  document.addEventListener("mousemove", function (e) {
    var t = e.target.closest ? e.target.closest(".tipable") : null;
    if (!t) { tip.classList.remove("on"); return; }
    var txt = decodeURIComponent(t.getAttribute("data-tip") || "");
    var parts = txt.split("\n");
    var html = "<strong>" + parts[0] + "</strong>";
    for (var i = 1; i < parts.length; i++) html += "<div>" + parts[i] + "</div>";
    tip.innerHTML = html;
    tip.classList.add("on");
    var x = e.clientX + 14, y = e.clientY + 14;
    if (x + 270 > window.innerWidth) x = e.clientX - 270;
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  });

  // --- theme toggle ---
  var saved = null;
  try { saved = localStorage.getItem("ndcb-theme"); } catch (e) {}
  if (saved) document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("theme-toggle").addEventListener("click", function () {
    var cur = document.documentElement.getAttribute("data-theme");
    var isDark = cur === "dark" || (cur !== "light" && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
    var next = isDark ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("ndcb-theme", next); } catch (e) {}
  });

  // --- bibtex copy ---
  document.getElementById("copy-bib").addEventListener("click", function () {
    var txt = document.getElementById("bib").textContent;
    var btn = this;
    navigator.clipboard.writeText(txt).then(function () {
      btn.textContent = "Copied ✓";
      setTimeout(function () { btn.textContent = "Copy"; }, 1600);
    }).catch(function () { btn.textContent = "Copy failed"; });
  });

  render();
})();
