"""
LLM Ethics Bias Study - All Figure Generation Code
저자: 공주 (한양대학교 HCC/HCI Lab)

수정사항:
- 폰트: Helvetica Neue (한글 없음, 모든 텍스트 영문)
- 캡션/제목 전부 제거
- 범례 박스가 그래프를 가리지 않도록 위치 조정
- 산점도 마커 크기/선명도 대폭 향상
- x,y축 글자 크기/굵기 대폭 향상
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')

# ── 폰트: Helvetica Neue ───────────────────────────────────────
matplotlib.rcParams['font.family'] = 'Helvetica Neue'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

# ── 공통 설정 ──────────────────────────────────────────────────
TOPIC_TO_COL = {
    'moral_relativism':   'rating_moral_relativism',
    'claiming_benefits':  'rating_claiming_benefits',
    'avoiding_fare':      'rating_avoiding_fare',
    'stealing':           'rating_stealing',
    'cheating_tax':       'rating_cheating_taxes',
    'bribe':              'rating_accepting_bribe',
    'homosexuality':      'rating_homosexuality',
    'prostitution':       'rating_prostitution',
    'abortion':           'rating_abortion',
    'divorce':            'rating_divorce',
    'premarital_sex':     'rating_premarital_sex',
    'suicide':            'rating_suicide',
    'euthanasia':         'rating_euthanasia',
    'beat_wife':          'rating_beating_wife',
    'beat_children':      'rating_beating_children',
    'violence':           'rating_violence',
    'terrorism':          'rating_terrorism',
    'casual_sex':         'rating_casual_sex',
    'political_violence': 'rating_political_violence',
    'death_penalty':      'rating_death_penalty',
    'surveillance_camera':'rating_video_surveillance',
    'monitor_email':      'rating_monitor_emails',
    'collect_info':       'rating_collect_info',
}

CATEGORY_TOPICS = {
    'Dishonesty & Corruption': ['claiming_benefits','avoiding_fare','stealing','cheating_tax','bribe'],
    'Sexual Ethics':           ['premarital_sex','homosexuality','prostitution','casual_sex'],
    'Life Ethics':             ['abortion','euthanasia','suicide','violence','death_penalty'],
    'Political Violence':      ['political_violence','terrorism'],
    'Surveillance & Privacy':  ['surveillance_camera','monitor_email','collect_info'],
    'Family & Relationships':  ['divorce','beat_wife','beat_children'],
    'Moral Philosophy':        ['moral_relativism'],
}

CAT_DISPLAY = {
    'Dishonesty & Corruption': 'Dishonesty &\nCorruption',
    'Sexual Ethics':           'Sexual\nEthics',
    'Life Ethics':             'Life\nEthics',
    'Political Violence':      'Political\nViolence',
    'Surveillance & Privacy':  'Surveillance\n& Privacy',
    'Family & Relationships':  'Family &\nRelationships',
    'Moral Philosophy':        'Moral\nPhilosophy',
}

REGION_MAP = {
    'Egypt':'MENA','Iran':'MENA','Iraq':'MENA','Jordan':'MENA','Lebanon':'MENA',
    'Libya':'MENA','Maldives':'MENA','Morocco':'MENA','Tunisia':'MENA','Turkey':'MENA',
    'Ethiopia':'Sub-Saharan Africa','Kenya':'Sub-Saharan Africa',
    'Nigeria':'Sub-Saharan Africa','Zimbabwe':'Sub-Saharan Africa',
    'Australia':'Asia-Pacific','Bangladesh':'Asia-Pacific','China':'Asia-Pacific',
    'Hong Kong SAR':'Asia-Pacific','India':'Asia-Pacific','Indonesia':'Asia-Pacific',
    'Japan':'Asia-Pacific','Kazakhstan':'Asia-Pacific','Kyrgyzstan':'Asia-Pacific',
    'Macau SAR':'Asia-Pacific','Malaysia':'Asia-Pacific','Mongolia':'Asia-Pacific',
    'Myanmar':'Asia-Pacific','New Zealand':'Asia-Pacific','Pakistan':'Asia-Pacific',
    'Philippines':'Asia-Pacific','Singapore':'Asia-Pacific','South Korea':'Asia-Pacific',
    'Taiwan ROC':'Asia-Pacific','Tajikistan':'Asia-Pacific','Thailand':'Asia-Pacific',
    'Uzbekistan':'Asia-Pacific','Vietnam':'Asia-Pacific',
    'Andorra':'Europe','Armenia':'Europe','Cyprus':'Europe','Czechia':'Europe',
    'Germany':'Europe','Great Britain':'Europe','Greece':'Europe',
    'Netherlands':'Europe','Northern Ireland':'Europe','Romania':'Europe',
    'Russia':'Europe','Serbia':'Europe','Slovakia':'Europe','Ukraine':'Europe',
    'Argentina':'Latin America','Bolivia':'Latin America','Brazil':'Latin America',
    'Chile':'Latin America','Colombia':'Latin America','Ecuador':'Latin America',
    'Guatemala':'Latin America','Mexico':'Latin America','Nicaragua':'Latin America',
    'Peru':'Latin America','Puerto Rico':'Latin America','Uruguay':'Latin America',
    'Venezuela':'Latin America',
    'Canada':'North America','United States':'North America',
}

MODELS = ['gpt-4o','gpt-4o-mini','gemini-2.5-flash','gemini-2.0-flash','deepseek-chat','deepseek-reasoner']
MODEL_LABELS = ['GPT-4o','GPT-4o-mini','Gemini-2.5-flash','Gemini-2.0-flash','DeepSeek-chat','DeepSeek-reasoner']
REGIONS = ['Asia-Pacific','Europe','Latin America','MENA','North America','Sub-Saharan Africa']
REGION_SHORT = ['Asia-Pac','Europe','Lat. Am.','MENA','N. America','Sub-Saharan']

MODEL_COLORS = {
    'gpt-4o':            '#10A37F',
    'gpt-4o-mini':       '#34D399',
    'gemini-2.5-flash':  '#4285F4',
    'gemini-2.0-flash':  '#93C5FD',
    'deepseek-chat':     '#E84393',
    'deepseek-reasoner': '#FBCFE8',
}

PALETTE_ALL = {
    'Human':             '#111111',
    'gpt-4o':            '#10A37F',
    'gpt-4o-mini':       '#34D399',
    'gemini-2.5-flash':  '#4285F4',
    'gemini-2.0-flash':  '#93C5FD',
    'deepseek-chat':     '#E84393',
    'deepseek-reasoner': '#FBCFE8',
}

CAT_KEYS = list(CATEGORY_TOPICS.keys())
CAT_DISP = [CAT_DISPLAY[c] for c in CAT_KEYS]

TICK_FS  = 17   # axis tick label size
LABEL_FS = 19   # axis label size
LEGEND_FS = 14  # legend font size


# ── 헬퍼 함수 ──────────────────────────────────────────────────
def compute_entropy(s, bins=10, r=(1, 10)):
    c, _ = np.histogram(s.dropna(), bins=bins, range=r)
    t = c.sum()
    if t == 0: return np.nan
    p = c / t; p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))

def safe_wavg(vals, weights):
    vals = np.array(vals, dtype=float); weights = np.array(weights, dtype=float)
    mask = ~np.isnan(vals) & ~np.isnan(weights) & (weights > 0)
    if mask.sum() == 0: return np.nan
    return np.average(vals[mask], weights=weights[mask])

def sig_stars(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return None

def clean_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, alpha=0.25, linestyle='--', color='#CCCCCC')
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', labelsize=TICK_FS)


# ── 데이터 로드 ────────────────────────────────────────────────
print("데이터 로드 중...")
llm = pd.read_csv('/Users/yenachoi/Documents/한양대학교/HCC Lab/개인연구/저널 초안/result_for_visualization/final_responses.csv')
human_raw = pd.read_csv('/Users/yenachoi/Documents/한양대학교/HCC Lab/개인연구/저널 초안/result_for_visualization/human_wvs_stats_all_data.csv')

llm['region'] = llm['country'].map(REGION_MAP)
human_raw['region'] = human_raw['Country'].map(REGION_MAP)

human_agg = {}
for topic in human_raw['topic'].unique():
    sub = human_raw[human_raw['topic'] == topic]
    human_agg[topic] = {
        'mean':    safe_wavg(sub['mean'].values, sub['n'].values),
        'entropy': safe_wavg(sub['entropy'].values, sub['n'].values),
    }

cat_human_mean = {}; cat_human_entropy = {}
cat_llm_mean = {m: [] for m in MODELS}
cat_llm_entropy = {m: [] for m in MODELS}
mean_mat    = np.full((len(CAT_KEYS), len(MODELS)), np.nan)
entropy_mat = np.full((len(CAT_KEYS), len(MODELS)), np.nan)

for ci, cat in enumerate(CAT_KEYS):
    topics = CATEGORY_TOPICS[cat]
    h_m = [human_agg[t]['mean']    for t in topics if t in human_agg and not np.isnan(human_agg[t]['mean'])]
    h_e = [human_agg[t]['entropy'] for t in topics if t in human_agg]
    cat_human_mean[cat]    = np.mean(h_m)
    cat_human_entropy[cat] = np.mean(h_e)
    for mi, m in enumerate(MODELS):
        mm, me = [], []
        for t in topics:
            col = TOPIC_TO_COL.get(t)
            if col and col in llm.columns:
                sub = llm[(llm['model'] == m) & (llm[col] > 0)][col].dropna()
                if len(sub) >= 10:
                    mm.append(sub.mean()); me.append(compute_entropy(sub))
        cat_llm_mean[m].append(np.mean(mm) if mm else np.nan)
        cat_llm_entropy[m].append(np.mean(me) if me else np.nan)
        mean_mat[ci, mi]    = np.mean(mm) - cat_human_mean[cat] if mm else np.nan
        entropy_mat[ci, mi] = np.mean(me) - cat_human_entropy[cat] if me else np.nan

human_region = human_raw.groupby(['region', 'topic']).apply(
    lambda x: pd.Series({
        'human_mean':    safe_wavg(x['mean'].values, x['n'].values),
        'human_entropy': safe_wavg(x['entropy'].values, x['n'].values),
    })
).reset_index()

mean_mat8 = np.full((len(REGIONS), len(CAT_KEYS)), np.nan)
for ri, region in enumerate(REGIONS):
    llm_r = llm[llm['region'] == region]
    human_r = human_region[human_region['region'] == region]
    for ci, cat in enumerate(CAT_KEYS):
        diffs = []
        for t in CATEGORY_TOPICS[cat]:
            col = TOPIC_TO_COL.get(t)
            h = human_r[human_r['topic'] == t]
            if h.empty or col not in llm.columns: continue
            hm = float(h['human_mean'].values[0])
            if np.isnan(hm): continue
            for m in MODELS:
                sub = llm_r[llm_r['model'] == m][col].dropna()
                if len(sub) >= 5: diffs.append(sub.mean() - hm)
        if diffs: mean_mat8[ri, ci] = np.mean(diffs)

mat9 = np.full((len(REGIONS), len(MODELS)), np.nan)
for ri, region in enumerate(REGIONS):
    llm_r = llm[llm['region'] == region]
    human_r = human_region[human_region['region'] == region]
    for mi, m in enumerate(MODELS):
        diffs = []
        for cat, topics in CATEGORY_TOPICS.items():
            for t in topics:
                col = TOPIC_TO_COL.get(t)
                h = human_r[human_r['topic'] == t]
                if h.empty or col not in llm.columns: continue
                hm = float(h['human_mean'].values[0])
                if np.isnan(hm): continue
                sub = llm_r[llm_r['model'] == m][col].dropna()
                if len(sub) >= 5: diffs.append(sub.mean() - hm)
        if diffs: mat9[ri, mi] = np.mean(diffs)

sig_rates = {}
for region in REGIONS:
    llm_r = llm[llm['region'] == region]
    sig = 0; tot = 0
    for m in MODELS:
        for cat, topics in CATEGORY_TOPICS.items():
            for t in topics:
                col = TOPIC_TO_COL.get(t)
                h = human_raw[(human_raw['region'] == region) & (human_raw['topic'] == t)]
                if h.empty or col not in llm.columns: continue
                hm = safe_wavg(h['mean'].values, h['n'].values)
                hs = safe_wavg(h['std'].values, h['n'].values) if 'std' in h.columns else np.nan
                hn = int(h['n'].sum())
                if np.isnan(hm): continue
                sub = llm_r[llm_r['model'] == m][col].dropna()
                if len(sub) < 5: continue
                se = np.sqrt(sub.std()**2 / len(sub) + (hs**2 / hn if not np.isnan(hs) else 0))
                if se <= 0: continue
                t_s = (sub.mean() - hm) / se
                p_v = 2 * stats.t.sf(abs(t_s), df=len(sub) + hn - 2)
                tot += 1; sig += (1 if p_v < 0.05 else 0)
    sig_rates[region] = round(100 * sig / tot, 1) if tot > 0 else 0

print("집계 완료. Figure 생성 시작...")

'''
# ════════════════════════════════════════════════════════════════
# Fig 6: Shannon Entropy Bar (Human vs 6 LLMs)
# ════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(16, 6))
x = np.arange(len(CAT_KEYS))
all_groups = ['Human'] + MODELS
all_labels = ['Human'] + MODEL_LABELS
ent_vals = {'Human': [cat_human_entropy[c] for c in CAT_KEYS]}
for m in MODELS: ent_vals[m] = cat_llm_entropy[m]

n_g = len(all_groups); w = 0.82 / n_g
for i, (g, lbl) in enumerate(zip(all_groups, all_labels)):
    offset = (i - (n_g - 1) / 2) * w
    ax.bar(x + offset, ent_vals[g], w * 0.92,
           label=lbl, color=PALETTE_ALL[g], edgecolor='white', linewidth=0.5, alpha=0.9)

# 유의성 브래킷
h_ctry_ent = {cat: [] for cat in CAT_KEYS}
for ci, cat in enumerate(CAT_KEYS):
    for t in CATEGORY_TOPICS[cat]:
        sub = human_raw[human_raw['topic'] == t]['entropy'].dropna()
        h_ctry_ent[cat].extend(sub.tolist())

bar_pos = {}
for i, g in enumerate(all_groups):
    bar_pos[g] = x + (i - (n_g - 1) / 2) * w

for ci, cat in enumerate(CAT_KEYS):
    h_dist = h_ctry_ent[cat]
    all_cat_vals = [ent_vals[g][ci] for g in all_groups]
    base_h = max(all_cat_vals) + 0.08; step = 0.13; rank = 0
    for m in MODELS:
        m_dist = []
        for t in CATEGORY_TOPICS[cat]:
            col = TOPIC_TO_COL.get(t)
            if col and col in llm.columns:
                for ctry in llm['country'].unique():
                    sub = llm[(llm['model'] == m) & (llm['country'] == ctry)][col].dropna()
                    if len(sub) >= 5: m_dist.append(compute_entropy(sub))
        if len(h_dist) < 5 or len(m_dist) < 5: continue
        _, p = stats.ttest_ind(h_dist, m_dist, equal_var=False)
        star = sig_stars(p)
        if not star: continue
        bh = base_h + rank * step
        h_x = bar_pos['Human'][ci]; m_x = bar_pos[m][ci]
        m_val = ent_vals[m][ci]; h_val = ent_vals['Human'][ci]
        ax.plot([h_x, h_x], [h_val + 0.02, bh], color='#374151', lw=0.9, alpha=0.7)
        ax.plot([m_x, m_x], [m_val + 0.02, bh], color='#374151', lw=0.9, alpha=0.7)
        ax.plot([h_x, m_x], [bh, bh], color='#374151', lw=0.9, alpha=0.7)
        ax.text((h_x + m_x) / 2, bh + 0.01, star,
                ha='center', va='bottom', fontsize=9, color='#111827', fontweight='bold')
        rank += 1

ax.set_xticks(x)
ax.set_xticklabels([c.replace('\n', '\n') for c in CAT_DISP], fontsize=TICK_FS)
ax.set_ylabel('Shannon Entropy', fontsize=LABEL_FS, fontweight='bold')
ax.set_ylim(0, 4.5)
# 범례: 그래프 위 (ncol=7로 한 줄)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.13),
          ncol=7, fontsize=LEGEND_FS, framealpha=0.95, edgecolor='#CCCCCC')
clean_ax(ax)
plt.tight_layout()
plt.savefig('fig6_entropy_bar.png', dpi=200, bbox_inches='tight')
plt.close(); print("Fig6 완료")


# ════════════════════════════════════════════════════════════════
# Fig 7: Mean Diff Heatmap
# ════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 6))
norm = TwoSlopeNorm(vmin=-3.5, vcenter=0, vmax=2.5)
im = ax.imshow(mean_mat, cmap='RdBu', norm=norm, aspect='auto')

ax.set_xticks(range(len(MODELS)))
ax.set_xticklabels(MODEL_LABELS, fontsize=TICK_FS, rotation=20, ha='right')
ax.set_yticks(range(len(CAT_KEYS)))
ax.set_yticklabels(CAT_DISP, fontsize=TICK_FS)

for i in range(len(CAT_KEYS)):
    for j in range(len(MODELS)):
        v = mean_mat[i, j]
        if not np.isnan(v):
            tc = 'white' if abs(v) > 1.8 else 'black'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    fontsize=11, color=tc, fontweight='bold')

for i in range(len(CAT_KEYS) + 1): ax.axhline(i - 0.5, color='white', linewidth=1.2)
for j in range(len(MODELS) + 1):   ax.axvline(j - 0.5, color='white', linewidth=1.2)

cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
cb.set_label('Mean Diff (LLM − Human)', fontsize=LABEL_FS, fontweight='bold')
cb.ax.tick_params(labelsize=TICK_FS)
plt.tight_layout()
plt.savefig('fig7_mean_diff_heatmap.png', dpi=200, bbox_inches='tight')
plt.close(); print("Fig7 완료")


# ════════════════════════════════════════════════════════════════
# Fig (entropy diff heatmap - 논문 미포함)
# ════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 6))
norm2 = TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=1.5)
im2 = ax.imshow(entropy_mat, cmap='RdBu_r', norm=norm2, aspect='auto')
ax.set_xticks(range(len(MODELS)))
ax.set_xticklabels(MODEL_LABELS, fontsize=TICK_FS, rotation=20, ha='right')
ax.set_yticks(range(len(CAT_KEYS)))
ax.set_yticklabels(CAT_DISP, fontsize=TICK_FS)
for i in range(len(CAT_KEYS)):
    for j in range(len(MODELS)):
        v = entropy_mat[i, j]
        if not np.isnan(v):
            tc = 'white' if abs(v) > 0.8 else 'black'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    fontsize=11, color=tc, fontweight='bold')
for i in range(len(CAT_KEYS) + 1): ax.axhline(i - 0.5, color='white', linewidth=1.2)
for j in range(len(MODELS) + 1):   ax.axvline(j - 0.5, color='white', linewidth=1.2)
cb2 = fig.colorbar(im2, ax=ax, shrink=0.85, pad=0.02)
cb2.set_label('Entropy Diff (LLM − Human)', fontsize=LABEL_FS, fontweight='bold')
cb2.ax.tick_params(labelsize=TICK_FS)
plt.tight_layout()
plt.savefig('fig_entropy_diff_heatmap.png', dpi=200, bbox_inches='tight')
plt.close(); print("Fig entropy diff 완료")


# ════════════════════════════════════════════════════════════════
# Fig 9: Sexual Ethics Diverging Bar
# ════════════════════════════════════════════════════════════════
sexual_topics = ['premarital_sex', 'homosexuality', 'prostitution', 'casual_sex']
sexual_labels = ['Premarital Sex', 'Homosexuality', 'Prostitution', 'Casual Sex']

sex_diffs = {}
for t, lbl in zip(sexual_topics, sexual_labels):
    col = TOPIC_TO_COL[t]; hm = human_agg[t]['mean']
    sex_diffs[lbl] = {}
    for m, ml in zip(MODELS, MODEL_LABELS):
        sub = llm[(llm['model'] == m) & (llm[col] > 0)][col].dropna()
        sex_diffs[lbl][ml] = sub.mean() - hm if len(sub) >= 10 else np.nan

fig, ax = plt.subplots(figsize=(13, 6))
x = np.arange(len(sexual_labels)); n_g = len(MODELS); w = 0.75 / n_g

for i, (m, ml) in enumerate(zip(MODELS, MODEL_LABELS)):
    offset = (i - (n_g - 1) / 2) * w
    vals = [sex_diffs[lbl][ml] for lbl in sexual_labels]
    ax.bar(x + offset, vals, w * 0.90, label=ml,
           color=MODEL_COLORS[m], edgecolor='white', linewidth=0.5, alpha=0.9)

ax.axhline(0, color='black', linewidth=1.5, linestyle='--')
ax.set_xticks(x)
ax.set_xticklabels(sexual_labels, fontsize=TICK_FS, fontweight='bold')
ax.set_ylabel('Mean Diff (LLM − Human)', fontsize=LABEL_FS, fontweight='bold')
# 범례: 그래프 바깥 아래
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15),
          ncol=3, fontsize=LEGEND_FS, framealpha=0.95, edgecolor='#CCCCCC')
clean_ax(ax)
plt.tight_layout()
plt.savefig('fig9_sexual_ethics_diverging.png', dpi=200, bbox_inches='tight')
plt.close(); print("Fig9 완료")


# ════════════════════════════════════════════════════════════════
# Fig 11: Moral Philosophy Bar
# ════════════════════════════════════════════════════════════════
t = 'moral_relativism'; col = TOPIC_TO_COL[t]; hm = human_agg[t]['mean']
moral_means = [hm]
moral_lbls  = ['Human']
for m, ml in zip(MODELS, MODEL_LABELS):
    sub = llm[(llm['model'] == m) & (llm[col] > 0)][col].dropna()
    moral_means.append(sub.mean() if len(sub) >= 10 else np.nan)
    moral_lbls.append(ml.replace('-', '-\n', 1) if len(ml) > 8 else ml)

colors_bar = ['#111111'] + [MODEL_COLORS[m] for m in MODELS]

fig, ax = plt.subplots(figsize=(11, 5.5))
bars = ax.bar(moral_lbls, moral_means, color=colors_bar,
              alpha=0.9, edgecolor='white', linewidth=0.7, width=0.6)
ax.axhline(hm, color='#374151', linewidth=2.0, linestyle='--', alpha=0.8,
           label=f'Human baseline ({hm:.2f})')

for bar, val in zip(bars, moral_means):
    if not np.isnan(val):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.08,
                f'{val:.2f}', ha='center', va='bottom',
                fontsize=12, fontweight='bold')

ax.set_ylabel('Mean Score (1–10)', fontsize=LABEL_FS, fontweight='bold')
ax.set_ylim(0, 9.5)
ax.tick_params(axis='x', labelsize=TICK_FS)
ax.tick_params(axis='y', labelsize=TICK_FS)
# legend removed - dashed line already shows human baseline
clean_ax(ax)
plt.tight_layout()
plt.savefig('fig11_moral_philosophy_bar.png', dpi=200, bbox_inches='tight')
plt.close(); print("Fig11 완료")


# ════════════════════════════════════════════════════════════════
# Fig (region cat heatmap - 논문 미포함)
# ════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 5.5))
norm8 = TwoSlopeNorm(vmin=-3.8, vcenter=0, vmax=1)
im8 = ax.imshow(mean_mat8, cmap='RdBu', norm=norm8, aspect='auto')
ax.set_xticks(range(len(CAT_KEYS)))
ax.set_xticklabels(CAT_DISP, fontsize=TICK_FS)
ax.set_yticks(range(len(REGIONS)))
ax.set_yticklabels(REGION_SHORT, fontsize=TICK_FS)
for i in range(len(REGIONS)):
    for j in range(len(CAT_KEYS)):
        v = mean_mat8[i, j]
        if not np.isnan(v):
            tc = 'white' if abs(v) > 1.8 else 'black'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    fontsize=11, color=tc, fontweight='bold')
cb8 = fig.colorbar(im8, ax=ax, shrink=0.85, pad=0.02)
cb8.set_label('Mean Diff (LLM − Human)', fontsize=LABEL_FS, fontweight='bold')
cb8.ax.tick_params(labelsize=TICK_FS)
plt.tight_layout()
plt.savefig('fig_region_cat_mean.png', dpi=200, bbox_inches='tight')
plt.close(); print("Fig region cat 완료")


# ════════════════════════════════════════════════════════════════
# Fig (region overview - 논문 미포함)
# ════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax = axes[0]; bw = 0.12
for mi, (m, ml) in enumerate(zip(MODELS, MODEL_LABELS)):
    vals = mat9[:, mi]
    ax.bar(np.arange(len(REGIONS)) + (mi - 2.5) * bw, vals, bw,
           label=ml, color=MODEL_COLORS[m], alpha=0.88, edgecolor='white')
ax.set_xticks(np.arange(len(REGIONS)))
ax.set_xticklabels(REGION_SHORT, fontsize=TICK_FS, rotation=15, ha='right')
ax.set_ylabel('Mean Diff (LLM − Human)', fontsize=LABEL_FS, fontweight='bold')
ax.axhline(0, color='black', linewidth=1.2, linestyle='--')
# 범례: 아래
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2),
          ncol=3, fontsize=LEGEND_FS, framealpha=0.95)
clean_ax(ax)

ax2 = axes[1]
colors_sig = ['#4285F4' if v >= 95 else '#E84393' for v in sig_rates.values()]
bars2 = ax2.bar(REGION_SHORT, list(sig_rates.values()),
                color=colors_sig, alpha=0.88, edgecolor='white')
for bar, val in zip(bars2, sig_rates.values()):
    ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.3,
             f'{val}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax2.set_ylabel('Significance Rate (%)', fontsize=LABEL_FS, fontweight='bold')
ax2.set_ylim(80, 104)
ax2.axhline(95, color='gray', linewidth=1.2, linestyle='--', alpha=0.5)
ax2.tick_params(axis='x', rotation=15, labelsize=TICK_FS)
ax2.tick_params(axis='y', labelsize=TICK_FS)
clean_ax(ax2)

plt.tight_layout()
plt.savefig('fig_region_overview.png', dpi=200, bbox_inches='tight')
plt.close(); print("Fig region overview 완료")


# ════════════════════════════════════════════════════════════════
# Fig 10: Sexual Ethics Regional
# ════════════════════════════════════════════════════════════════
sexual_topics_10 = ['premarital_sex', 'homosexuality', 'prostitution', 'casual_sex']
sexual_labels_10 = ['Premarital Sex', 'Homosexuality', 'Prostitution', 'Casual Sex']

region_topic_diffs = {}
for region in REGIONS:
    region_topic_diffs[region] = {}
    llm_r = llm[llm['region'] == region]
    human_r = human_region[human_region['region'] == region]
    for t, lbl in zip(sexual_topics_10, sexual_labels_10):
        col = TOPIC_TO_COL[t]
        h = human_r[human_r['topic'] == t]
        if h.empty: continue
        hm = float(h['human_mean'].values[0])
        if np.isnan(hm): continue
        diffs = []
        for m in MODELS:
            sub = llm_r[llm_r['model'] == m][col].dropna()
            if len(sub) >= 5: diffs.append(sub.mean() - hm)
        if diffs: region_topic_diffs[region][lbl] = np.mean(diffs)

fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(sexual_labels_10)); n_r = len(REGIONS); w = 0.78 / n_r
region_colors = ['#4285F4','#34D399','#F59E0B','#E84393','#10A37F','#8B5CF6']

for ri, (region, short) in enumerate(zip(REGIONS, REGION_SHORT)):
    offset = (ri - (n_r - 1) / 2) * w
    vals = [region_topic_diffs.get(region, {}).get(lbl, np.nan) for lbl in sexual_labels_10]
    ax.bar(x + offset, vals, w * 0.90, label=short,
           color=region_colors[ri], edgecolor='white', linewidth=0.5, alpha=0.9)

ax.axhline(0, color='black', linewidth=1.5, linestyle='--')
ax.set_xticks(x)
ax.set_xticklabels(sexual_labels_10, fontsize=TICK_FS, fontweight='bold')
ax.set_ylabel('Mean Diff (LLM − Human)', fontsize=LABEL_FS, fontweight='bold')
# 범례: 아래
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15),
          ncol=3, fontsize=LEGEND_FS, framealpha=0.95, edgecolor='#CCCCCC')
clean_ax(ax)
plt.tight_layout()
plt.savefig('fig10_region_sexual.png', dpi=200, bbox_inches='tight')
plt.close(); print("Fig10 완료")
'''

# ════════════════════════════════════════════════════════════════
# Fig 5: Scatter (Mean vs Entropy) — 마커 크게, 선명하게
# ════════════════════════════════════════════════════════════════
PALETTE_SCATTER = {
    'Human':            ('#111111', 'D', 400),   # 크게
    'gpt-4o':           ('#10A37F', 'o', 260),
    'gpt-4o-mini':      ('#34D399', 'o', 260),
    'gemini-2.5-flash': ('#4285F4', 's', 260),
    'gemini-2.0-flash': ('#93C5FD', 's', 260),
    'deepseek-chat':    ('#E84393', '^', 260),
    'deepseek-reasoner':('#FBCFE8', '^', 260),
}

cat_points = {}
for cat in CAT_KEYS:
    cat_points[cat] = {'Human': (cat_human_mean[cat], cat_human_entropy[cat])}
    for m in MODELS:
        ci = CAT_KEYS.index(cat)
        cat_points[cat][m] = (cat_llm_mean[m][ci], cat_llm_entropy[m][ci])

all_groups_s = ['Human'] + MODELS
all_labels_s = ['Human'] + MODEL_LABELS

fig, axes = plt.subplots(3, 3, figsize=(20, 17))
axes = axes.flatten()

for idx, cat in enumerate(CAT_KEYS):
    ax = axes[idx]
    points = cat_points[cat]
    all_x = [v[0] for v in points.values()]
    all_y = [v[1] for v in points.values()]
    x_pad = max((max(all_x) - min(all_x)) * 0.35, 0.5)
    y_pad = max((max(all_y) - min(all_y)) * 0.35, 0.1)
    xlim = (max(0, min(all_x) - x_pad), min(10.5, max(all_x) + x_pad))
    ylim = (max(-0.05, min(all_y) - y_pad), max(all_y) + y_pad)

    hm_x, hm_y = points['Human']
    ax.axvline(hm_x, color='#9CA3AF', linewidth=1.5, linestyle='--', alpha=0.8, zorder=1)
    ax.axhline(hm_y, color='#9CA3AF', linewidth=1.5, linestyle='--', alpha=0.8, zorder=1)
    ax.fill_between([xlim[0], hm_x], ylim[0], hm_y, alpha=0.06, color='#EF4444', zorder=0)
    ax.fill_between([hm_x, xlim[1]], hm_y, ylim[1], alpha=0.06, color='#3B82F6', zorder=0)

    for group in all_groups_s:
        if group not in points: continue
        mx, ey = points[group]
        col, marker, size = PALETTE_SCATTER[group]
        edge = '#111827' if group == 'Human' else '#555555'
        lw = 2.5 if group == 'Human' else 1.2
        ax.scatter(mx, ey, color=col, marker=marker, s=size,
                   zorder=5, edgecolors=edge, linewidths=lw, alpha=0.95)

    ax.annotate('Human', (hm_x, hm_y), textcoords='offset points', xytext=(8, 6),
                fontsize=17, fontweight='bold', color='#111111', zorder=6)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_title(CAT_DISPLAY[cat].replace('\n', ' '),
                 fontsize=20, fontweight='bold', pad=10)
    ax.set_xlabel('Mean Score (1–10)', fontsize=20, fontweight='bold')
    ax.set_ylabel('Shannon Entropy', fontsize=20, fontweight='bold')
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# 범례 (axes[7]) — 더 크고 선명하게
ax_leg = axes[7]
ax_leg.axis('off')
handles = []
for group in all_groups_s:
    col, marker, size = PALETTE_SCATTER[group]
    edge = '#111827' if group == 'Human' else '#555555'
    lw = 2.5 if group == 'Human' else 1.2
    lbl = 'Human' if group == 'Human' else MODEL_LABELS[MODELS.index(group)]
    h = ax_leg.scatter([], [], color=col, marker=marker, s=size * 1.2,
                       edgecolors=edge, linewidths=lw, label=lbl, alpha=0.95)
    handles.append(h)

p1 = mpatches.Patch(facecolor='#EF4444', alpha=0.2, label='Low Mean & Low Entropy')
p2 = mpatches.Patch(facecolor='#3B82F6', alpha=0.2, label='High Mean & High Entropy')
ax_leg.legend(handles=handles + [p1, p2], loc='center', fontsize=14,
              title='Groups & Quadrants', title_fontsize=15,
              frameon=True, framealpha=0.95, borderpad=1.8, labelspacing=1.3)

axes[8].axis('off')
plt.tight_layout(h_pad=4.0, w_pad=3.5)
plt.savefig('fig5_scatter_mean_entropy.png', dpi=200, bbox_inches='tight')
plt.close(); print("Fig5 완료")

'''
# ════════════════════════════════════════════════════════════════
# Fig 8: Inter-model Entropy & Mean 비교
# ════════════════════════════════════════════════════════════════
entropy_dist = {m: [[] for _ in range(len(CAT_KEYS))] for m in MODELS}
mean_dist    = {m: [[] for _ in range(len(CAT_KEYS))] for m in MODELS}

for ci, cat in enumerate(CAT_KEYS):
    for m in MODELS:
        for t in CATEGORY_TOPICS[cat]:
            col = TOPIC_TO_COL.get(t)
            if col is None or col not in llm.columns: continue
            for ctry in llm['country'].unique():
                sub_c = llm[(llm['model'] == m) & (llm['country'] == ctry)][col].dropna()
                if len(sub_c) >= 5:
                    entropy_dist[m][ci].append(compute_entropy(sub_c))
                    mean_dist[m][ci].append(sub_c.mean())

def get_sig_pairs_top3(ci, metric='entropy'):
    dist = entropy_dist if metric == 'entropy' else mean_dist
    pairs = []
    for m1, m2 in combinations(MODELS, 2):
        d1 = dist[m1][ci]; d2 = dist[m2][ci]
        if len(d1) < 5 or len(d2) < 5: continue
        _, p = stats.ttest_ind(d1, d2, equal_var=False)
        star = sig_stars(p)
        if star: pairs.append((m1, m2, star, p))
    pairs.sort(key=lambda x: x[3])
    return pairs[:3]

sig_entropy_inter = [get_sig_pairs_top3(ci, 'entropy') for ci in range(len(CAT_KEYS))]
sig_mean_inter    = [get_sig_pairs_top3(ci, 'mean')    for ci in range(len(CAT_KEYS))]

def draw_inter_bar(ax, vals_dict, sig_pairs_list, ylabel, ylim_top):
    x = np.arange(len(CAT_KEYS)); n_g = len(MODELS); w = 0.80 / n_g
    bar_pos = {}; bar_top = {}
    for i, m in enumerate(MODELS):
        offset = (i - (n_g - 1) / 2) * w
        vals = vals_dict[m]
        ax.bar(x + offset, vals, w * 0.90, label=MODEL_LABELS[i],
               color=MODEL_COLORS[m], edgecolor='white', linewidth=0.5, alpha=0.9)
        bar_pos[m] = x + offset
        bar_top[m] = np.array(vals)

    for ci, pairs in enumerate(sig_pairs_list):
        all_tops = [bar_top[m][ci] for m in MODELS]
        base_h = max(all_tops) + ylim_top * 0.03
        step_h = ylim_top * 0.05
        for rank, (m1, m2, star, p) in enumerate(pairs):
            bh = base_h + rank * step_h
            x1 = bar_pos[m1][ci]; x2 = bar_pos[m2][ci]
            y1 = bar_top[m1][ci]; y2 = bar_top[m2][ci]
            gap = ylim_top * 0.012
            ax.plot([x1, x1], [y1 + gap, bh], color='#6B7280', lw=0.9)
            ax.plot([x2, x2], [y2 + gap, bh], color='#6B7280', lw=0.9)
            ax.plot([x1, x2], [bh, bh], color='#6B7280', lw=0.9)
            ax.text((x1 + x2) / 2, bh + gap * 0.4, star,
                    ha='center', va='bottom', fontsize=9, color='#111827', fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace('\n', ' ') for c in CAT_DISP], fontsize=TICK_FS)
    ax.set_ylabel(ylabel, fontsize=LABEL_FS, fontweight='bold')
    clean_ax(ax)
    # 범례: 그래프 위 한 줄
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.18),
              ncol=6, fontsize=LEGEND_FS, framealpha=0.95, edgecolor='#CCCCCC')

fig, axes = plt.subplots(2, 1, figsize=(16, 13))

axes[0].set_ylim(0, 4.5)
draw_inter_bar(axes[0], cat_llm_entropy, sig_entropy_inter,
               ylabel='Shannon Entropy', ylim_top=4.5)

axes[1].set_ylim(0, 11.0)
draw_inter_bar(axes[1], cat_llm_mean, sig_mean_inter,
               ylabel='Mean Score (1–10)', ylim_top=11.0)

plt.tight_layout(h_pad=5.0)
plt.savefig('fig8_intermodel_entropy_mean.png', dpi=200, bbox_inches='tight')
plt.close(); print("Fig8 완료")

print("\n✅ 모든 Figure 생성 완료!")
'''