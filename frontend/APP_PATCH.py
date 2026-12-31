#!/usr/bin/env python3
"""Run from the frontend/ folder: python3 APP_PATCH.py
Edits src/App.tsx so the Charts and Forecast screens use the new components.
Stops without writing anything if App.tsx no longer looks as expected."""
import re, sys
path = 'src/App.tsx'
s = open(path, encoding='utf-8').read()

def cut(start, end, new):
    global s
    a = s.find(start)
    b = s.find(end, a + len(start)) if a >= 0 else -1
    if a < 0 or b < 0:
        sys.exit(f'Not changed: could not find the block starting "{start[:50]}"')
    s = s[:a] + new + s[b:]

# 1. new Charts screen
cut("{activeTab === 'Charts' && <section", "{activeTab === 'Intelligence' && <section",
    "{activeTab === 'Charts' && <section className=\"workspace-view\"><EurUsdChart adapter={chartAdapter} brand=\"EUR/USD V6\" refreshSignal={chartRefreshSignal} onAnalysis={handleChartAnalysis} onLoading={handleChartLoading}/><ChartAnalysisPanel analysis={chartAnalysis}/></section>}\n\n        ")
# 2. forecast screen chart
s, n = re.subn(r"<MarketChart forecast=\{forecastRows\} referencePrice=\{Number\(forecast\.reference_price\)\}/>",
    "<ForecastPathChart referencePrice={Number(forecast.reference_price)} points={forecastRows.filter((r) => r.lower_90 != null && r.upper_90 != null).map((r) => ({ time: r.timestamp, median: r.median_price, lower50: r.lower_50 ?? undefined, upper50: r.upper_50 ?? undefined, lower90: r.lower_90!, upper90: r.upper_90! }))}/>", s)
if n != 1:
    sys.exit('Not changed: could not find the Forecast chart')
# 3. imports and keep app-level refresh plus technical-analysis context wired
react_import = "import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';"
if react_import not in s:
    sys.exit('Not changed: could not find React imports')
s = s.replace(react_import, "import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';")
state_anchor = "const [data, setData] = useState<Partial<Record<Tab, Json>>>({});"
if state_anchor not in s:
    sys.exit('Not changed: could not find app data state')
s = s.replace(state_anchor, state_anchor + "\n  const [chartRefreshSignal, setChartRefreshSignal] = useState(0);\n  const [chartAnalysis, setChartAnalysis] = useState<ChartSourceMetadata | null>(null);")
refresh_anchor = "function refreshActive() { void loadTab(activeTab, true); }"
updated_anchor = "const [updatedAt, setUpdatedAt] = useState<Partial<Record<Tab, Date>>>({});"
if updated_anchor not in s:
    sys.exit('Not changed: could not find last-updated state')
s = s.replace(updated_anchor, updated_anchor + "\n  const handleChartAnalysis = useCallback((value: ChartSourceMetadata | null) => { setChartAnalysis(value); if (value) setUpdatedAt((previous) => ({ ...previous, Charts: new Date() })); }, []);\n  const handleChartLoading = useCallback((loading: boolean) => setLoadingTab(loading ? 'Charts' : null), []);")
if refresh_anchor not in s:
    sys.exit('Not changed: could not find refresh handler')
s = s.replace(refresh_anchor, "function refreshActive() { if (activeTab === 'Charts') setChartRefreshSignal((v) => v + 1); else void loadTab(activeTab, true); }")
marker = "import ExtendedWorkspace from './ExtendedWorkspace';"
if marker not in s:
    sys.exit('Not changed: could not find the imports')
s = s.replace(marker, marker + "\nimport { ChartAnalysisPanel, EurUsdChart, ForecastPathChart, createV6Adapter, type ChartSourceMetadata } from './eurusd-chart';\n\nconst chartAdapter = createV6Adapter();")
# 4. remove the old TradingView-library import and its two chart components and their time helper
s, n = re.subn(r"import \{[^}]*\} from 'lightweight-charts';\n", '', s)
for name in ('MarketChart', 'StudyChart', 'chartTime'):
    m = re.search(rf"^(?:export )?function {name}\b.*?^\}}\n", s, flags=re.S | re.M)
    if not m:
        sys.exit(f'Not changed: could not find function {name}')
    s = s[:m.start()] + s[m.end():]
open(path, 'w', encoding='utf-8').write(s)
print('src/App.tsx updated. Now run: npm install && npm run build')
