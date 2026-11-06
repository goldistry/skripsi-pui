// Tempel di Console Chrome (F12 -> tab Console) saat halaman organisasi Petra di Google Scholar sedang terbuka.
// Mengikuti tombol ">" sampai halaman terakhir (jeda 3-6 detik), lalu mengunduh scholar_org_petra.csv.
(async () => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const rows = [], seen = new Set();
  let doc = document;
  for (let i = 0; i < 80; i++) {
    doc.querySelectorAll('div.gsc_1usr').forEach(card => {
      const a = card.querySelector('h3.gs_ai_name a, .gs_ai_name a');
      if (!a) return;
      const id = new URL(a.getAttribute('href'), location.origin).searchParams.get('user');
      if (!id || seen.has(id)) return;
      seen.add(id);
      const txt = sel => (card.querySelector(sel)?.textContent || '').trim();
      rows.push([id, a.textContent.trim(), txt('.gs_ai_aff'), txt('.gs_ai_eml'),
                 (txt('.gs_ai_cby').match(/\d+/) || [''])[0]]);
    });
    console.log(`halaman ${i + 1}: total ${rows.length} profil`);
    const btn = doc.querySelector('button.gs_btnPR');
    if (!btn || btn.disabled) break;
    const m = (btn.getAttribute('onclick') || '').match(/window\.location='([^']+)'/);
    if (!m) break;
    const next = m[1].replace(/\\x([0-9a-f]{2})/gi, (_, h) => String.fromCharCode(parseInt(h, 16)));
    await sleep(3000 + Math.random() * 3000);
    const html = await (await fetch(next, { credentials: 'include' })).text();
    doc = new DOMParser().parseFromString(html, 'text/html');
    if (!doc.querySelector('div.gsc_1usr')) {
      console.warn('Halaman berikutnya tidak berisi daftar profil (CAPTCHA/login?). Berhenti; data sejauh ini tetap diunduh.');
      break;
    }
  }
  const esc = v => `"${String(v).replace(/"/g, '""')}"`;
  const csv = 'scholar_id,nama_gs,afiliasi_gs,email_gs,cited_total\n' + rows.map(r => r.map(esc).join(',')).join('\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob(['﻿' + csv], { type: 'text/csv' }));
  link.download = 'scholar_org_petra.csv';
  link.click();
  console.log(`Selesai: ${rows.length} profil -> scholar_org_petra.csv (cek folder Downloads)`);
})();