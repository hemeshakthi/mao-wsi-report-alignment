from backend.ot_engine import OTEngine
import torch, h5py

engine = OTEngine('backend/data')
print('Testing text-based and patch-based CBIR...')

q_text = 'infiltrating malignant adenocarcinoma glands with cribriform architecture'
q_vec = engine._encode_text_mean_pooled([q_text])[0]

results = []
for c in engine.cases_metadata:
    cid = c['id']
    with h5py.File(f'backend/data/embeddings/{cid}.h5', 'r') as h:
        pe = torch.from_numpy(h['patch_embeddings'][:]).float()
        coords = h['patch_coordinates'][:]
        phrases = [p.decode('utf-8') if isinstance(p, bytes) else str(p) for p in h['phrase_texts'][:]]
        se = torch.from_numpy(h['phrase_embeddings'][:]).float()
        
    with torch.no_grad():
        zi = torch.nn.functional.normalize(torch.nn.functional.linear(pe, engine.w_v, engine.b_v), p=2, dim=1)
        sj = torch.nn.functional.normalize(torch.nn.functional.linear(se, engine.w_t, engine.b_t), p=2, dim=1)
        sims = (zi @ q_vec).numpy()
        best_idx = int(sims.argmax())
        best_sim = float(sims[best_idx])
        
        # Match with phrase in that case
        p_sims = (zi[best_idx:best_idx+1] @ sj.t()).squeeze(0).numpy()
        best_phrase_idx = int(p_sims.argmax())
        best_phrase = phrases[best_phrase_idx]
        
    results.append({
        'patient_id': c['patient_id'],
        'organ': c['organ'],
        'sim': round(best_sim, 4),
        'coord': [int(coords[best_idx, 0]), int(coords[best_idx, 1])],
        'matching_phrase': best_phrase[:65]
    })

results.sort(key=lambda x: x['sim'], reverse=True)
print('\n=== Top Similar Histology Matches across TCGA for adenocarcinoma query ===')
for r in results[:5]:
    print(f"{r['patient_id']} ({r['organ']}): sim={r['sim']} | Phrase: {r['matching_phrase']}")
