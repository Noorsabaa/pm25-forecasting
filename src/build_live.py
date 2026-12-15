"""src/build_live.py -- builds dashboard/live.html from dashboard/template.html (same design as the replay dashboard,
but the data come from /api/live and the forecasts are computed in the browser by the saved GRU).
    python src/build_live.py
"""
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
t = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8")


def sub(old, new, regex=False):
    global t
    if regex:
        t2, n = re.subn(old, lambda m: new, t, count=1)
    else:
        n = t.count(old); t2 = t.replace(old, new, 1)
    assert n >= 1, f"template changed, pattern not found: {old[:50]}"
    t = t2


sub("<script>\nconst D=/*__DATA__*/null;\n(function(){",
    '<script src="gru.js"></script>\n<script src="live_loader.js"></script>\n<script>\n(async function(){\n'
    "let D;try{D=await window.loadLive(m=>{document.getElementById('mode').textContent=m;});}"
    "catch(e){document.getElementById('mode').innerHTML='<b>Live data unavailable:</b> '+String(e.message||e);return;}")
sub(r"\$\('mode'\)\.innerHTML='<b>Replay mode</b>[^\n]*\n",
    "$('mode').innerHTML='<b>Live mode</b>: real OpenAQ readings and Open-Meteo weather, fetched '+D.meta.fetched.replace('T',' ').slice(0,16)+' UTC. '"
    "+'Forecasts are computed in your browser by the saved GRU models (set B, quantile loss, mean of '+D.meta.models.length+' seeds).'"
    "+(D.meta.stopped?' <b>OpenAQ stopped the refresh ('+D.meta.stopped+'); showing older data.</b>':'')+(D.meta.notes.length?' Some calls failed: '+D.meta.notes.join('; ').slice(0,200):'');\n", regex=True)
sub("const first=onset(C[ci],lo+24);if(first>0)t=first-3;", "t=hi;")
sub("metrics();render();",
    "$('mcap').textContent='';$('mtbl').innerHTML='<tr><td>Test-period accuracy is shown in the replay dashboard (index.html). The live page has no ground truth for the future hours it forecasts.</td></tr>';"
    "$('foot').innerHTML='Model: GRU, trained on set B (Pakistan plus international cities) with the multi-quantile loss, mean of '+D.meta.models.length+' seeds, running in the browser (dashboard/gru.js, checked against PyTorch). "
    "PM2.5 is the mean of the 10 most recently active OpenAQ monitors per city, hourly, spikes above 1000 removed; missing hours are left missing and handled by the same fill-for-3-hours rule as in training. "
    "Weather is the Open-Meteo forecast-model analysis, not ERA5 as in training, so small shifts are possible. Times are Pakistan time (PKT, UTC+5). Research prototype, not an official air-quality product.';render();")
sub("What happened afterwards (replay only)", "Later readings (none yet: live)")
sub('Replaying <b id="when">', 'Showing <b id="when">')
sub("<h1>PM2.5 forecast dashboard</h1>", "<h1>PM2.5 forecast dashboard &middot; live</h1>")
sub("<title>", "<title>Live: ") if "<title>" in t else None
(ROOT / "dashboard" / "live.html").write_text(t, encoding="utf-8")
print("wrote dashboard/live.html", len(t) // 1024, "KB")
