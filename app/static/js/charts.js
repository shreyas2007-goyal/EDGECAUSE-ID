(function () {
  window.EdgeCharts = {
    drawTimeSeries: function (canvas, seriesList, labels) {
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth || 600;
      const h = canvas.clientHeight || 240;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      if (!seriesList || !seriesList.length || !seriesList[0].length) {
        ctx.fillStyle = "#64748B";
        ctx.font = "13px Inter, sans-serif";
        ctx.fillText("No signal data available.", 16, 32);
        return;
      }

      const pad = { l: 44, r: 16, t: 18, b: 26 };
      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;

      let minV = Infinity, maxV = -Infinity;
      seriesList.forEach(arr => arr.forEach(v => { if (v < minV) minV = v; if (v > maxV) maxV = v; }));
      if (minV === maxV) { minV -= 1; maxV += 1; }

      ctx.strokeStyle = "#E3E8EF";
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const y = pad.t + (ph * i) / 4;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
        const val = (maxV - ((maxV - minV) * i) / 4).toFixed(2);
        ctx.fillStyle = "#64748B"; ctx.font = "11px Inter, sans-serif";
        ctx.fillText(val, 4, y + 4);
      }

      const colors = ["#168C91", "#356FC5", "#D69E36", "#C94C4C", "#26845B", "#6D28D9"];
      seriesList.forEach((arr, sIdx) => {
        ctx.strokeStyle = colors[sIdx % colors.length];
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        arr.forEach((v, i) => {
          const x = pad.l + (pw * i) / Math.max(1, arr.length - 1);
          const y = pad.t + ph - ((v - minV) / (maxV - minV)) * ph;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
      });

      if (labels && labels.length) {
        let lx = pad.l;
        labels.forEach((lbl, idx) => {
          ctx.fillStyle = colors[idx % colors.length];
          ctx.fillRect(lx, 4, 10, 4);
          ctx.fillStyle = "#64748B";
          ctx.font = "11px Inter, sans-serif";
          ctx.fillText(lbl, lx + 14, 10);
          lx += 70;
        });
      }
    },

    drawBarChart: function (canvas, items) {
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth || 500;
      const h = canvas.clientHeight || 220;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      if (!items || !items.length) {
        ctx.fillStyle = "#64748B";
        ctx.font = "13px Inter, sans-serif";
        ctx.fillText("Not evaluated yet.", 16, 32);
        return;
      }

      const pad = { l: 42, r: 16, t: 20, b: 34 };
      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;
      const bw = Math.min(48, (pw / items.length) * 0.6);

      ctx.strokeStyle = "#E3E8EF";
      for (let i = 0; i <= 4; i++) {
        const y = pad.t + (ph * i) / 4;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      }

      items.forEach((it, i) => {
        const val = Math.max(0, Math.min(1, Number(it.value || 0)));
        const cx = pad.l + (pw * (i + 0.5)) / items.length;
        const bh = val * ph;
        ctx.fillStyle = it.color || "#168C91";
        ctx.fillRect(cx - bw / 2, pad.t + ph - bh, bw, bh);
        ctx.fillStyle = "#64748B";
        ctx.font = "11px Inter, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(String(it.label), cx, h - 12);
        ctx.fillText(val.toFixed(2), cx, pad.t + ph - bh - 5);
      });
      ctx.textAlign = "left";
    }
  };
})();
