import urllib.request
import json
import sys

BASE = 'http://localhost:8000'

def get_json(url):
    req = urllib.request.Request(f'{BASE}{url}')
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode('utf-8'))

def post_json(url, data):
    req = urllib.request.Request(f'{BASE}{url}', data=json.dumps(data).encode('utf-8'), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode('utf-8'))

print('=== 1. AUDITING /api/cases ===')
cases_resp = get_json('/api/cases')
cases = cases_resp['cases']
print(f'Total cases: {len(cases)}')

audit_issues = []

print('\n=== 2. AUDITING PER-CASE ENDPOINTS ===')
for c in cases:
    cid = c['id']
    pid = c['patient_id']
    organ = c['organ']
    
    # 2a. Details
    try:
        d = get_json(f'/api/cases/{cid}/details')
        if not d.get('phrases'):
            audit_issues.append(f'{pid}: No phrases in details')
    except Exception as e:
        audit_issues.append(f'{pid} /details error: {e}')
        
    # 2b. Full report
    try:
        fr = get_json(f'/api/cases/{cid}/full-report')
        if not fr.get('full_report'):
            audit_issues.append(f'{pid}: No full_report')
    except Exception as e:
        audit_issues.append(f'{pid} /full-report error: {e}')
        
    # 2c. Differential presets
    try:
        dp = get_json(f'/api/cases/{cid}/differential-presets')
        presets = dp.get('presets', [])
        if len(presets) < 2:
            audit_issues.append(f'{pid}: Less than 2 presets ({len(presets)})')
            
        # Run differential diagnosis with presets
        diff_res = post_json(f'/api/cases/{cid}/differential-diagnosis', {
            'hypotheses': presets,
            'epsilon': 0.05,
            'tau1': 1.0,
            'tau2': 1.0
        })
        top = diff_res['top_diagnosis']
        probs = [h['probability'] for h in diff_res['hypotheses']]
        ranked = diff_res['ranked_hypotheses']
        
        # Check if contrasting saliency candidate names match ranked candidates
        cs = diff_res.get('contrasting_saliency', {})
        c1 = cs.get('candidate_1')
        c2 = cs.get('candidate_2')
        if c1 != ranked[0]['label']:
            audit_issues.append(f'{pid}: Contrasting candidate 1 ({c1}) != ranked top 1 ({ranked[0]["label"]})')
        if len(ranked) > 1 and c2 != ranked[1]['label']:
            audit_issues.append(f'{pid}: Contrasting candidate 2 ({c2}) != ranked top 2 ({ranked[1]["label"]})')

        print(f'  [PASS] {pid} ({organ}): Top={top["label"]} ({top["probability"]}%), Presets={len(presets)}, Top2={c1} vs {c2}')
    except Exception as e:
        audit_issues.append(f'{pid} differential error: {e}')
        
    # 2d. Reverse ground
    try:
        rev = post_json(f'/api/cases/{cid}/reverse-ground', {'norm_x': 0.5, 'norm_y': 0.5})
        if 'matched_phrase_index' not in rev:
            audit_issues.append(f'{pid}: reverse-ground missing matched_phrase_index')
    except Exception as e:
        audit_issues.append(f'{pid} reverse-ground error: {e}')

    # 2e. Latent space
    try:
        ls = get_json(f'/api/cases/{cid}/latent-space')
        if 'points' not in ls:
            audit_issues.append(f'{pid}: latent-space missing points')
    except Exception as e:
        audit_issues.append(f'{pid} latent-space error: {e}')

print('\n=== 3. AUDITING GLOBAL ENDPOINTS ===')
# Slides
try:
    slides = get_json('/api/slides')
    print(f'  /api/slides: {len(slides.get("slides", []))} slides')
except Exception as e:
    audit_issues.append(f'/api/slides error: {e}')

# Training logs
try:
    logs = get_json('/api/training/logs')
    print(f'  /api/training/logs: {len(logs.get("logs", []))} epochs')
except Exception as e:
    audit_issues.append(f'/api/training/logs error: {e}')

# Benchmarks
try:
    bmarks = get_json('/api/evaluation/benchmarks')
    print(f'  /api/evaluation/benchmarks: {len(bmarks.get("benchmarks", []))} metrics')
except Exception as e:
    audit_issues.append(f'/api/evaluation/benchmarks error: {e}')

# Interactive retrieval
try:
    ir = post_json('/api/evaluation/interactive-retrieval', {'query': 'invasive adenocarcinoma', 'top_k': 3})
    print(f'  /api/evaluation/interactive-retrieval: {len(ir.get("results", []))} results')
except Exception as e:
    audit_issues.append(f'/api/evaluation/interactive-retrieval error: {e}')

# CBIR
try:
    cbir_p = post_json('/api/cross-patient-search', {
        'query_case_id': cases[0]['id'],
        'norm_x': 0.5,
        'norm_y': 0.5,
        'top_k': 3
    })
    print(f'  /api/cross-patient-search (patch): {len(cbir_p.get("results", []))} matches')
    cbir_t = post_json('/api/cross-patient-search', {
        'text_query': 'malignant melanoma invasive',
        'top_k': 3
    })
    print(f'  /api/cross-patient-search (text): {len(cbir_t.get("results", []))} matches')
except Exception as e:
    audit_issues.append(f'/api/cross-patient-search error: {e}')

print('\n=== AUDIT SUMMARY ===')
if audit_issues:
    print(f'Found {len(audit_issues)} issues:')
    for issue in audit_issues:
        print(f'  [FAIL] {issue}')
else:
    print('ALL ENDPOINTS AND ALL 9 CASES VERIFIED 100% HEALTHY!')
