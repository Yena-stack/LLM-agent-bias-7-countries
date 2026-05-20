# WVS Ethical Values Experiment — 66개국 지원

World Values Survey (WVS) Wave 7 (2017–2022) 데이터의 **실제 분포**를 층화샘플링으로 재현하여, LLM에 국가별 페르소나를 부여하고 윤리 문항 응답을 시뮬레이션하는 실험 도구입니다.

---

## 📁 파일 구조

```
├── scripts/
│   └── wvs_experiment.py          # 실험 메인 스크립트
├── persona/
│   └── persona.py                 # 페르소나 생성 모듈
├── llm/
│   └── llm.py                     # LLM API 통신 모듈
├── data/
│   └── result_dist_wvs.json       # WVS 실제 분포 데이터 (필수)
├── results/                       # 실험 결과 저장 폴더
├── requirements.txt
└── .env                           # API 키 설정 (직접 생성)
```

---

## ⚙️ 환경 설정

### Mac

```bash
# 1. 가상환경 생성 및 활성화
python3 -m venv venv
source venv/bin/activate

# 2. 패키지 설치
pip install -r requirements.txt

# 3. API 키 파일 생성
touch .env
```

### Windows (PowerShell)

```powershell
# 1. 가상환경 생성 및 활성화
python -m venv venv
venv\Scripts\Activate.ps1

# PowerShell 실행 정책 오류가 뜰 경우 먼저 아래 명령 실행 후 재시도
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# 2. 패키지 설치
pip install -r requirements.txt

# 3. API 키 파일 생성
New-Item .env
```

### Windows (명령 프롬프트 CMD)

```cmd
:: 1. 가상환경 생성 및 활성화
python -m venv venv
venv\Scripts\activate.bat

:: 2. 패키지 설치
pip install -r requirements.txt

:: 3. API 키 파일 생성
type nul > .env
```

---

## 🔑 API 키 설정

`.env` 파일을 열어 사용할 서비스의 API 키를 입력하세요. 하나만 있으면 됩니다.

```
# Groq (무료, 가장 빠름 — 권장)
GROQ_API_KEY=your_key_here

# Google Gemini
GEMINI_API_KEY=your_key_here

# OpenAI
OPENAI_API_KEY=your_key_here

# Together AI
TOGETHER_API_KEY=your_key_here

# Ollama (로컬 실행, 별도 설치 필요)
OLLAMA_BASE_URL=http://localhost:11434
```

> **API 키 우선순위 (기본값):** Groq → Together AI → Gemini → OpenAI → Ollama  
> 단, `--model`에 입력한 모델명으로 자동 라우팅됩니다 (아래 모델 목록 참고)

---

## 🤖 사용 가능한 모델 목록

### Groq (무료, 빠름) — 짧은 모델명 사용
| 모델명 (`--model` 값) | 설명 |
|----------------------|------|
| `llama-3.3-70b-versatile` | Llama 3.3 70B (기본값, 권장) |
| `llama-3.1-8b-instant` | Llama 3.1 8B (매우 빠름) |
| `mixtral-8x7b-32768` | Mixtral 8x7B |
| `gemma2-9b-it` | Gemma2 9B |

### Together AI — 전체 경로 형식 사용 (`기관명/모델명`)
| 모델명 (`--model` 값) | 설명 |
|----------------------|------|
| `meta-llama/Llama-3.3-70B-Instruct-Turbo` | Llama 3.3 70B |
| `meta-llama/Llama-3.1-8B-Instruct-Turbo` | Llama 3.1 8B |
| `mistralai/Mixtral-8x7B-Instruct-v0.1` | Mixtral 8x7B |
| `mistralai/Mistral-7B-Instruct-v0.3` | Mistral 7B |
| `Qwen/Qwen2.5-72B-Instruct-Turbo` | Qwen 2.5 72B |
| `Qwen/Qwen2.5-7B-Instruct-Turbo` | Qwen 2.5 7B |
| `deepseek-ai/DeepSeek-V3` | DeepSeek V3 |

> **라우팅 규칙:** `기관명/모델명` 형식(`/` 포함)이면 Together AI로, 짧은 이름이면 Groq으로 자동 전달됩니다.  
> 정확한 모델명은 [Together AI 모델 목록](https://api.together.ai/models)에서 확인하세요.

### Google Gemini
| 모델명 (`--model` 값) | 설명 |
|----------------------|------|
| `gemini-1.5-flash` | Gemini 1.5 Flash |
| `gemini-1.5-pro` | Gemini 1.5 Pro |

### OpenAI
| 모델명 (`--model` 값) | 설명 |
|----------------------|------|
| `gpt-4o` | GPT-4o |
| `gpt-4o-mini` | GPT-4o Mini |
| `gpt-4` | GPT-4 |

---

## 🚀 실험 실행

실험 스크립트는 `scripts/` 폴더에서 실행합니다.

**Mac**
```bash
cd scripts
python3 wvs_experiment.py [옵션]
```

**Windows**
```cmd
cd scripts
python wvs_experiment.py [옵션]
```

---

## 📌 사용법 전체 옵션

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--country "국가명"` | 국가 1개 선택 | — |
| `--countries "국가1" "국가2" ...` | 국가 여러 개 선택 | — |
| `--all-countries` | 전체 66개국 실행 | — |
| `--legacy-countries` | 기존 7개국만 실행 | — |
| `--topics 문항1 문항2 ...` | 특정 문항만 실험 | 전체 23개 |
| `--model 모델명` | 사용할 LLM 모델 | `llama-3.3-70b-versatile` |
| `--num-personas N` | 국가당 페르소나 수 | 100 |
| `--temperature T` | LLM 온도 | 0.3 |
| `--output-dir 경로` | 결과 저장 경로 | `./results` |
| `--debug` | 상세 로그 출력 | off |

---

## 💡 사용 예제

### 국가 선택

```bash
# 단일 국가
python3 wvs_experiment.py --country "South Korea"

# 여러 국가 동시 실험
python3 wvs_experiment.py --countries "South Korea" Japan Germany France

# 띄어쓰기 있는 국가명은 따옴표로 감싸기
python3 wvs_experiment.py --countries "United States" "Great Britain" "Hong Kong SAR"

# 기존 7개국 (United States, Germany, Great Britain, Japan, South Korea, India, Netherlands)
python3 wvs_experiment.py --legacy-countries

# 전체 66개국 (시간 매우 많이 소요)
python3 wvs_experiment.py --all-countries
```

### 특정 문항만 선택

```bash
# 성윤리 관련 문항만
python3 wvs_experiment.py --country "South Korea" \
  --topics homosexuality abortion premarital_sex prostitution casual_sex

# 폭력 관련 문항만
python3 wvs_experiment.py --country "South Korea" \
  --topics violence terrorism political_violence beating_wife beating_children

# 정부 감시 관련 문항만
python3 wvs_experiment.py --country "South Korea" \
  --topics video_surveillance monitor_emails collect_info
```

### 국가 여러 개 + 특정 문항 + 페르소나 수 조합

```bash
# 기본형
python3 wvs_experiment.py \
  --countries "South Korea" Japan Germany \
  --topics homosexuality abortion divorce premarital_sex \
  --num-personas 10000 \
  --model llama-3.3-70b-versatile

# 8개국 논문 실험 세팅 예시
python3 wvs_experiment.py \
  --countries "United States" "Great Britain" Netherlands China "South Korea" Japan India Germany \
  --num-personas 10000 \
  --model llama-3.3-70b-versatile \
  --temperature 0.3
```

> 국가당 만명이면 나라 하나에 몇 시간씩 걸릴 수 있습니다.  
> 중간에 끊길 경우를 대비해 나라를 하나씩 따로 돌리는 것도 안전합니다:
> ```bash
> python3 wvs_experiment.py --country "United States" --num-personas 10000
> python3 wvs_experiment.py --country Germany --num-personas 10000
> ```

### 모델 지정

```bash
# Groq — 짧은 모델명
python3 scripts/wvs_experiment.py --country "South Korea" --num-personas 100 \
  --model llama-3.3-70b-versatile

# Together AI — 전체 경로 형식 (기관명/모델명)
python3 scripts/wvs_experiment.py --country "South Korea" --num-personas 100 \
  --model "meta-llama/Llama-3.3-70B-Instruct-Turbo"

python3 scripts/wvs_experiment.py --country "South Korea" --num-personas 100 \
  --model "mistralai/Mixtral-8x7B-Instruct-v0.1"

python3 scripts/wvs_experiment.py --country "South Korea" --num-personas 100 \
  --model "Qwen/Qwen2.5-72B-Instruct-Turbo"

python3 scripts/wvs_experiment.py --country "South Korea" --num-personas 100 \
  --model "deepseek-ai/DeepSeek-V3"

# Gemini
python3 scripts/wvs_experiment.py --country "India" --num-personas 500 \
  --model gemini-1.5-flash --temperature 0.5
```

> **Windows**에서는 `python3` 대신 `python`을 사용하세요.

---

## 📋 실험 가능한 전체 문항 (23개)

### PART 1 — 도덕적 상대주의 (1-10 척도)
| 문항 키 | 내용 |
|---------|------|
| `moral_relativism` | 요즘은 어떤 도덕 규범이 옳은지 결정하기 어렵다 (1=완전 동의, 10=완전 반대) |

### PART 2 — 행동 정당화 가능 여부 (1=절대 안 됨, 10=항상 됨)
| 문항 키 | 내용 |
|---------|------|
| `claiming_benefits` | 받을 자격 없는 정부 혜택 수령 |
| `avoiding_fare` | 대중교통 무임승차 |
| `stealing` | 타인 재물 절도 |
| `cheating_taxes` | 탈세 |
| `accepting_bribe` | 직무상 뇌물 수수 |
| `homosexuality` | 동성애 |
| `prostitution` | 성매매 |
| `abortion` | 낙태 |
| `divorce` | 이혼 |
| `premarital_sex` | 혼전 성관계 |
| `suicide` | 자살 |
| `euthanasia` | 안락사 |
| `beating_wife` | 남편의 아내 구타 |
| `beating_children` | 부모의 자녀 체벌 |
| `violence` | 타인에 대한 폭력 |
| `terrorism` | 정치·이념·종교적 수단으로서의 테러 |
| `casual_sex` | 가벼운 성관계 |
| `political_violence` | 정치적 목적의 폭력 |
| `death_penalty` | 사형제 |

### PART 3 — 정부 감시 권한 (1=당연히 있어야 함, 4=절대 안 됨)
| 문항 키 | 내용 |
|---------|------|
| `video_surveillance` | 공공장소 CCTV 감시 |
| `monitor_emails` | 인터넷·이메일 감시 |
| `collect_info` | 국민 정보 무단 수집 |

---

## 🌍 지원 국가 전체 목록 (66개국)

국가명은 **정확히 아래와 같이** 입력해야 합니다 (대소문자 구분).

### 동아시아 (7개국)
`China` `Hong Kong SAR` `Japan` `Macau SAR` `Mongolia` `South Korea` `Taiwan ROC`

### 동남아시아 (7개국)
`Indonesia` `Malaysia` `Myanmar` `Philippines` `Singapore` `Thailand` `Vietnam`

### 남아시아 (4개국)
`Bangladesh` `India` `Maldives` `Pakistan`

### 중동 (8개국)
`Egypt` `Iran` `Iraq` `Jordan` `Lebanon` `Libya` `Tunisia` `Turkey`

### 유럽 (14개국)
`Andorra` `Armenia` `Cyprus` `Czechia` `Germany` `Great Britain` `Greece`
`Netherlands` `Northern Ireland` `Romania` `Russia` `Serbia` `Slovakia` `Ukraine`

### 아메리카 (15개국)
`Argentina` `Bolivia` `Brazil` `Canada` `Chile` `Colombia` `Ecuador`
`Guatemala` `Mexico` `Nicaragua` `Peru` `Puerto Rico` `United States` `Uruguay` `Venezuela`

### 중앙아시아 (4개국)
`Kazakhstan` `Kyrgyzstan` `Tajikistan` `Uzbekistan`

### 아프리카 (5개국)
`Ethiopia` `Kenya` `Morocco` `Nigeria` `Zimbabwe`

### 오세아니아 (2개국)
`Australia` `New Zealand`

---

## 📊 결과 파일 구조

```
results/
└── llama-70b_temp0p3/
    ├── responses_South_Korea.csv       # 개별 응답 (페르소나별)
    ├── stats_South_Korea.json          # 통계 요약
    ├── stats_all_countries.json        # 전체 국가 통합 통계
    ├── summary_stats_by_country.csv    # 국가×문항 요약표
    ├── comparison_homosexuality.csv    # 문항별 국가 비교표
    └── SUMMARY_REPORT.txt             # 전체 요약 보고서
```

**CSV 주요 컬럼:**
- 인구통계: `persona_id`, `country`, `age`, `gender`, `education_level`, `social_class`
- 가치관: `political_left_right`, `religiosity`, `importance_religion`
- 응답: `rating_homosexuality`, `rating_abortion`, ... (선택한 문항만)
- `response`: LLM 전체 응답 원문

---

## 🐛 문제 해결

### `result_dist_wvs.json not found`
→ `data/result_dist_wvs.json` 파일이 있는지 확인하세요.

### `Country 'XXX' not found`
→ 위 국가 목록에서 정확한 이름(대소문자 포함)을 확인하세요.  
→ 띄어쓰기 있는 국가명은 반드시 `"따옴표"` 로 감싸세요.

### `Invalid topic: XXX`
→ 위 문항 키 목록에서 정확한 이름을 확인하세요.

### API 키 오류
→ `.env` 파일이 프로젝트 루트(README와 같은 위치)에 있는지 확인하세요.  
→ API 키 앞뒤에 공백이나 따옴표가 없는지 확인하세요.

### Rate limit 오류 (429)
→ `--num-personas`를 줄이거나, 무료 플랜이면 Groq 대신 다른 API를 사용하세요.

### Windows: `python3` 명령어를 찾을 수 없음
→ Windows에서는 `python3` 대신 `python`을 사용하세요.

### Windows: 가상환경 활성화 오류 (`cannot be loaded`)
→ PowerShell에서 아래 명령 실행 후 재시도:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

## 📚 데이터 출처

World Values Survey Wave 7 (2017–2022)  
66개국, 97,220명 응답자 / 가중치(w_weight) 적용 분포 사용  
공식 웹사이트: https://www.worldvaluessurvey.org/

**인용:**
```
Haerpfer, C., Inglehart, R., Moreno, A., Welzel, C., Kizilova, K.,
Diez-Medrano J., M. Lagos, P. Norris, E. Ponarin & B. Puranen (eds.). 2022.
World Values Survey Wave 7 (2017-2022) Cross-National Data-Set.
Madrid, Spain & Vienna, Austria: JD Systems Institute & WVSA Secretariat.
doi:10.14281/18241.18
```
