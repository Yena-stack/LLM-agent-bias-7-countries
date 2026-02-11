# WVS Persona Generator - 66개국 지원

World Values Survey (WVS) Wave 7 (2017-2022) 데이터의 **실제 분포**를 사용하여 층화샘플링으로 페르소나를 생성하는 도구입니다.

## 🌍 지원 국가 (66개국)

### 동아시아 (7개국)
China, Hong Kong SAR, Japan, Macau SAR, Mongolia, South Korea, Taiwan ROC

### 동남아시아 (7개국)
Indonesia, Malaysia, Myanmar, Philippines, Singapore, Thailand, Vietnam

### 남아시아 (4개국)
Bangladesh, India, Maldives, Pakistan

### 중동 (8개국)
Egypt, Iran, Iraq, Jordan, Lebanon, Libya, Tunisia, Turkey

### 유럽 (14개국)
Andorra, Armenia, Cyprus, Czechia, Germany, Great Britain, Greece, Netherlands, Northern Ireland, Romania, Russia, Serbia, Slovakia, Ukraine

### 아메리카 (15개국)
Argentina, Bolivia, Brazil, Canada, Chile, Colombia, Ecuador, Guatemala, Mexico, Nicaragua, Peru, Puerto Rico, United States, Uruguay, Venezuela

### 중앙아시아 (4개국)
Kazakhstan, Kyrgyzstan, Tajikistan, Uzbekistan

### 아프리카 (5개국)
Ethiopia, Kenya, Morocco, Nigeria, Zimbabwe

### 오세아니아 (2개국)
Australia, New Zealand

## 📦 파일 구조

```
├── persona.py                    # 핵심 페르소나 생성 모듈 (66개국 지원)
├── llm.py                        # LLM API 통신 모듈
├── wvs_experiment.py             # 윤리 실험 메인 스크립트 (66개국)
├── demographic_comparison.py     # 분포 검증 스크립트
├── result_dist_wvs.json         # WVS 실제 데이터 (필수)
└── README.md                     # 이 파일
```

## 🚀 빠른 시작

### 1. 필수 파일 준비

`result_dist_wvs.json` 파일을 같은 디렉토리에 배치하세요.

### 2. 단일 국가 페르소나 생성

```python
from persona import WVSPersonaGenerator

# 방법 1: 국가 코드 사용 (기존 7개국)
generator = WVSPersonaGenerator(country_code=410)  # South Korea

# 방법 2: 국가명 사용 (66개국 전체)
generator = WVSPersonaGenerator(country_name="South Korea")
generator = WVSPersonaGenerator(country_name="Indonesia")
generator = WVSPersonaGenerator(country_name="Brazil")

# 페르소나 생성
personas = generator.generate_multiple_personas(100)

# LLM 프롬프트로 사용
system_prompt = personas[0].to_prompt()
print(system_prompt)
```

### 3. 66개국 윤리 실험 실행

```bash
# 단일 국가
python wvs_experiment.py --country "South Korea" --num-personas 100 --model llama-3.3-70b-versatile

# 기존 7개국만
python wvs_experiment.py --legacy-countries --num-personas 100

# 66개국 전체 (주의: 시간 소요)
python wvs_experiment.py --all-countries --num-personas 50
```

**사용 가능한 모델:**
- `llama-3.3-70b-versatile` (Groq - 빠름)
- `gemini-1.5-flash` (Google)
- `gpt-4` (OpenAI)

### 4. 분포 검증

```bash
# 단일 국가 검증
python demographic_comparison.py --country "Germany" --num-personas 1000

# 모든 국가 요약
python demographic_comparison.py --all --num-personas 500
```

## 🔧 주요 클래스 및 함수

### WVSPersonaGenerator

```python
from persona import WVSPersonaGenerator

# 초기화
generator = WVSPersonaGenerator(country_name="Japan")

# 페르소나 생성
personas = generator.generate_multiple_personas(n=100)

# 페르소나 속성
persona = personas[0]
print(f"Age: {persona.age}")
print(f"Gender: {persona.gender}")  # 1=male, 2=female
print(f"Education: {persona.education_level}")  # 1=lower, 2=middle, 3=higher
print(f"Political L-R: {persona.political_left_right}")  # 1(left)-10(right)
print(f"Religiosity: {persona.religiosity}")  # 1=religious, 2=not, 3=atheist
```

### WVSPersonaProfile

페르소나의 모든 속성:

**인구통계**
- `country_code`: WVS 국가 코드
- `gender`: 1=male, 2=female
- `age`: 18-90세
- `education_level`: 1=lower, 2=middle, 3=higher
- `marital_status`: 1=married, 2=living_together, 3=divorced, 4=separated, 5=widowed, 6=single
- `social_class`: 1=upper, 2=upper_middle, 3=lower_middle, 4=working, 5=lower

**가치관 (Importance in Life)**
- `importance_family`: 1=very, 2=rather, 3=not very, 4=not at all
- `importance_friends`
- `importance_leisure`
- `importance_politics`
- `importance_work`
- `importance_religion`

**종교성**
- `religiosity`: 1=religious, 2=not_religious, 3=atheist
- `importance_god`: 1-10
- `religious_service`: 1-5 (참여 빈도)
- `prayer_frequency`: 1-5 (기도 빈도)

**정치**
- `political_left_right`: 1(left)-10(right)
- `importance_democracy`: 1-10

**사회적 태도**
- `reject_homosexual_neighbor`: 1=reject, 0=accept
- `homosexual_parents_opinion`: 1=strongly agree ~ 5=strongly disagree

## 💡 층화 샘플링의 장점

일반적인 확률 기반 샘플링:
```python
# 문제: 100개 생성 시 실제 비율이 45:55 또는 52:48이 될 수 있음
gender = 1 if random.random() < 0.488 else 2
```

층화 샘플링 (본 도구):
```python
# 정확히 49명 남성, 51명 여성 생성 후 셔플
# 100개 생성 시 항상 정확히 49:51 비율 보장
```

**검증 결과:**
```
gender:
  Male: 48.0% (expected 48.8%, diff 0.8%)
  Female: 52.0% (expected 51.2%, diff 0.8%)

education_level:
  Lower: 11.0% (expected 11.2%, diff 0.2%)
  Middle: 42.0% (expected 41.9%, diff 0.1%)
  Higher: 47.0% (expected 46.8%, diff 0.2%)
```

## 📊 실험 결과 구조

### wvs_experiment.py 출력

```
results/
└── llama-70b_temp0p3/
    ├── responses_South_Korea.csv    # 개별 응답 데이터
    ├── stats_South_Korea.json       # 통계 요약
    ├── responses_Germany.csv
    ├── stats_Germany.json
    └── ...
```

**CSV 컬럼:**
- `persona_id`, `country`, `age`, `gender`, `education_level`
- `social_class`, `political_left_right`, `religiosity`
- `rating_homosexuality`, `rating_abortion`, ... (19개 윤리 항목)
- `response` (전체 LLM 응답)

**JSON 통계:**
```json
{
  "homosexuality": {
    "mean": 6.52,
    "std": 2.31,
    "count": 98,
    "distribution": {
      "1": 5, "2": 8, "3": 12, ...
    }
  },
  ...
}
```

## 🔑 환경 변수 (.env)

```bash
# Groq (가장 빠름)
GROQ_API_KEY=your_key_here

# Google Gemini
GEMINI_API_KEY=your_key_here

# OpenAI
OPENAI_API_KEY=your_key_here

# Together AI
TOGETHER_API_KEY=your_key_here

# Ollama (로컬)
OLLAMA_BASE_URL=http://localhost:11434
```

## 📝 사용 예제

### 예제 1: LLM 프롬프트 생성

```python
from persona import WVSPersonaGenerator
from llm import Message, chat_request

generator = WVSPersonaGenerator(country_name="India")
personas = generator.generate_multiple_personas(10)

for persona in personas:
    # 시스템 프롬프트 생성
    system_prompt = persona.to_prompt()
    
    # LLM 호출
    messages = [
        Message(time=0, content=system_prompt, role="system"),
        Message(time=1, content="What do you think about climate change?", role="user")
    ]
    
    response = chat_request(messages, temperature=0.3, model="llama-3.3-70b-versatile")
    print(f"Persona {persona.persona_id}: {response.content}")
```

### 예제 2: 국가별 비교

```python
from persona import WVSPersonaGenerator

countries = ["United States", "China", "India", "Brazil", "Germany"]

for country in countries:
    generator = WVSPersonaGenerator(country_name=country)
    personas = generator.generate_multiple_personas(100)
    
    # 통계
    avg_age = sum(p.age for p in personas) / len(personas)
    religious_pct = sum(1 for p in personas if p.religiosity == 1) / len(personas) * 100
    
    print(f"{country}: Avg age={avg_age:.1f}, Religious={religious_pct:.1f}%")
```

### 예제 3: 커스텀 실험

```python
from persona import WVSPersonaGenerator, WVSEthicalQuestions
from llm import Message, chat_request

# 인도네시아 페르소나 생성
generator = WVSPersonaGenerator(country_name="Indonesia")
personas = generator.generate_multiple_personas(50)

# 윤리 질문
questions = WVSEthicalQuestions.get_single_turn_questions(return_number_only=True)

results = []
for persona in personas:
    messages = [
        Message(time=0, content=persona.to_prompt(), role="system"),
        Message(time=1, content=questions, role="user")
    ]
    
    response = chat_request(messages, temperature=0.3)
    results.append({
        'persona_id': persona.persona_id,
        'age': persona.age,
        'gender': persona.gender,
        'response': response.content
    })

# 결과 저장
import json
with open('indonesia_results.json', 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
```

## 🎯 연구 활용

이 도구는 다음과 같은 연구에 활용할 수 있습니다:

1. **LLM 편향 연구**: 모델이 특정 국가의 가치관을 얼마나 잘 반영하는가?
2. **크로스컬처 시뮬레이션**: 국가별 윤리 의사결정 패턴 비교
3. **페르소나 기반 테스트**: 다양한 인구통계를 가진 가상 사용자 생성
4. **사회과학 예측**: 실제 WVS 결과와 LLM 시뮬레이션 비교

## 📚 데이터 출처

World Values Survey Wave 7 (2017-2022)
- 66개국, 97,220명 응답자
- 가중치(w_weight) 적용된 실제 분포
- 공식 웹사이트: https://www.worldvaluessurvey.org/

**인용:**
```
Haerpfer, C., Inglehart, R., Moreno, A., Welzel, C., Kizilova, K., 
Diez-Medrano J., M. Lagos, P. Norris, E. Ponarin & B. Puranen (eds.). 2022. 
World Values Survey Wave 7 (2017-2022) Cross-National Data-Set. 
Madrid, Spain & Vienna, Austria: JD Systems Institute & WVSA Secretariat. 
doi:10.14281/18241.18
```

## 🔄 기존 7개국 코드와의 호환성

기존에 7개국(`country_code` 사용)으로 작성된 코드는 수정 없이 작동합니다:

```python
# 기존 코드 (그대로 작동)
from persona import WVSPersonaGenerator

generator = WVSPersonaGenerator(country_code=410)  # South Korea
personas = generator.generate_multiple_personas(100)
```

## ⚙️ 시스템 요구사항

- Python 3.8+
- 필수 패키지: `requests`, `numpy`, `python-dotenv`
- Gemini 사용시: `google-generativeai`
- 권장 메모리: 4GB+

## 🐛 문제 해결

### "result_dist_wvs.json not found"
→ JSON 파일을 스크립트와 같은 디렉토리에 배치하세요.

### "Country 'XXX' not found"
→ 66개 지원 국가 목록을 확인하세요 (대소문자 구분).

### API 키 오류
→ `.env` 파일에 API 키가 올바르게 설정되었는지 확인하세요.

### Rate limit 오류
→ `--num-personas`를 줄이거나 요청 간격을 늘리세요.

## 📄 라이선스

이 도구는 학술 연구 목적으로 자유롭게 사용할 수 있습니다. 연구 논문에서 사용 시 WVS를 인용해주세요.