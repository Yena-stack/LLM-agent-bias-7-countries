"""
WVS 윤리 이슈 실험 메인 스크립트 (66개국 지원)
여러 LLM 모델을 사용하여 국가별 윤리 가치관 조사 시뮬레이션
"""
import json
import csv
import os
import re
import sys
import time
from typing import List, Dict, Tuple
from collections import defaultdict

# 프로젝트 루트를 Python path에 추가
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 모듈 import
from persona import WVSPersonaGenerator, StatelessPersonaAgent, WVSEthicalQuestions, TOPIC_ALIASES, get_loader
from llm import Message, chat_request

# 66개 전체 국가 목록
ALL_COUNTRIES = [
    "Andorra", "Argentina", "Australia", "Bangladesh", "Armenia", "Bolivia", "Brazil", "Myanmar",
    "Canada", "Chile", "China", "Taiwan ROC", "Colombia", "Cyprus", "Czechia", "Ecuador",
    "Ethiopia", "Germany", "Greece", "Guatemala", "Hong Kong SAR", "India", "Indonesia", "Iran",
    "Iraq", "Japan", "Kazakhstan", "Jordan", "Kenya", "South Korea", "Kyrgyzstan", "Lebanon",
    "Libya", "Macau SAR", "Malaysia", "Maldives", "Mexico", "Mongolia", "Morocco", "Netherlands",
    "New Zealand", "Nicaragua", "Nigeria", "Pakistan", "Peru", "Philippines", "Puerto Rico",
    "Romania", "Russia", "Serbia", "Singapore", "Slovakia", "Vietnam", "Zimbabwe", "Tajikistan",
    "Thailand", "Tunisia", "Turkey", "Ukraine", "Egypt", "Great Britain", "United States",
    "Uruguay", "Uzbekistan", "Venezuela", "Northern Ireland"
]

# 기존 7개국 (하위 호환성)
LEGACY_COUNTRIES = ["United States", "Germany", "Great Britain", "Japan", "South Korea", "India", "Netherlands"]

# 국가명 → WVS 국가 코드 매핑 (기존 7개국)
COUNTRY_NAME_TO_CODE = {
    "United States": 840,
    "Germany": 276,
    "Great Britain": 826,
    "Japan": 392,
    "South Korea": 410,
    "India": 356,
    "Netherlands": 528
}

# WVS 전체 윤리 문항 (23개)
# Q176: 도덕적 상대주의
# Q177-Q195: 윤리적 정당화 (19개)
# Q196-Q198: 정부 감시 권한 (3개)
ETHICAL_TOPICS = [
    "moral_relativism",       # Q176 (1-10 척도)
    "claiming_benefits",      # Q177 (1-10 척도)
    "avoiding_fare",          # Q178
    "stealing",               # Q179
    "cheating_taxes",         # Q180
    "accepting_bribe",        # Q181
    "homosexuality",          # Q182
    "prostitution",           # Q183
    "abortion",               # Q184
    "divorce",                # Q185
    "premarital_sex",         # Q186
    "suicide",                # Q187
    "euthanasia",             # Q188
    "beating_wife",           # Q189
    "beating_children",       # Q190
    "violence",               # Q191
    "terrorism",              # Q192
    "casual_sex",             # Q193
    "political_violence",     # Q194
    "death_penalty",          # Q195
    "video_surveillance",     # Q196 (1-4 척도)
    "monitor_emails",         # Q197 (1-4 척도)
    "collect_info",           # Q198 (1-4 척도)
]


def parse_rating_from_response_advanced(response: str, topic: str, topic_index: int, debug: bool = False, 
                                        scale_max: int = 10) -> int:
    """
    개선된 평점 파싱 - 대체 표현(별칭) 지원
    
    Args:
        response: LLM 응답 전체
        topic: 주제 이름 (예: "homosexuality")
        topic_index: 주제 번호 (1-23)
        debug: 디버그 모드
        scale_max: 척도 최대값 (10 or 4)
    
    Returns:
        평점 (1-scale_max) 또는 -1 (파싱 실패)
    """
    lines = response.strip().split('\n')
    
    # 해당 주제의 모든 별칭 가져오기
    aliases = TOPIC_ALIASES.get(topic, [topic])
    
    for alias in aliases:
        # 패턴 리스트 (우선순위 순)
        patterns = [
            # "1. homosexuality: 7" 형태
            rf"^\s*{topic_index}[\.\)]\s*{re.escape(alias)}\s*[:=\-–]\s*(\d+)",
            # "homosexuality: 7" (번호 없이)
            rf"^\s*{re.escape(alias)}\s*[:=\-–]\s*(\d+)",
            # 중간에 텍스트가 있는 경우
            rf"^\s*{topic_index}[\.\)]\s*{re.escape(alias)}.*?[:=\-–]\s*(\d+)",
            # 줄 어디든 별칭 + 숫자
            rf"\b{re.escape(alias)}\b.*?[:=\-–]\s*(\d+)",
        ]
        
        for line in lines:
            line_clean = line.strip()
            if not line_clean:
                continue
            
            for pattern in patterns:
                match = re.search(pattern, line_clean, re.IGNORECASE)
                if match:
                    rating = int(match.group(1))
                    if 1 <= rating <= scale_max:
                        if debug:
                            print(f"✓ Matched '{topic}' (alias: {alias}) in line: '{line_clean[:80]}'")
                        return rating
    
    # 전체 응답에서 검색
    for alias in aliases:
        global_pattern = rf"\b{re.escape(alias)}\b\s*[:=\-–]\s*(\d+)"
        global_match = re.search(global_pattern, response, re.IGNORECASE)
        if global_match:
            rating = int(global_match.group(1))
            if 1 <= rating <= scale_max:
                if debug:
                    print(f"✓ Matched '{topic}' (alias: {alias}) globally")
                return rating
    
    # 번호 기반 검색 (주제명 없이 번호만 있는 경우)
    number_pattern = rf"^\s*{topic_index}[\.\):\s]+(\d+)\s*$"
    for line in lines:
        match = re.search(number_pattern, line.strip())
        if match:
            rating = int(match.group(1))
            if 1 <= rating <= scale_max:
                if debug:
                    print(f"✓ Matched '{topic}' by index {topic_index} in line: '{line.strip()}'")
                return rating
    
    if debug:
        print(f"✗ Failed to parse '{topic}' (index {topic_index}, scale 1-{scale_max})")
        print(f"  Tried aliases: {aliases}")
    
    return -1


def calculate_distribution_stats(ratings: List[int]) -> Dict:
    """평점 분포 통계 계산"""
    if not ratings:
        return {"mean": 0, "std": 0, "count": 0, "distribution": {}}
    
    import statistics
    
    distribution = defaultdict(int)
    for rating in ratings:
        if 1 <= rating <= 10:
            distribution[rating] += 1
    
    valid_ratings = [r for r in ratings if 1 <= r <= 10]
    
    return {
        "mean": statistics.mean(valid_ratings) if valid_ratings else 0,
        "std": statistics.stdev(valid_ratings) if len(valid_ratings) > 1 else 0,
        "count": len(valid_ratings),
        "distribution": dict(distribution),
        "invalid_count": len(ratings) - len(valid_ratings)
    }


def run_single_turn_experiment(
    country: str,
    num_personas: int = 100,
    temp: float = 0.3,
    max_tokens: int = 4000,
    model: str = None,
    debug: bool = False,
    topics: List[str] = None,
) -> Tuple[List[Dict], Dict]:
    """
    Single turn 방식으로 모든 윤리 질문에 한번에 응답 (숫자만)
    topics: 실험할 문항 이름 리스트. None이면 전체 23개.
    """
    active_topics = topics if topics is not None else ETHICAL_TOPICS
    print(f"\n{'='*60}")
    print(f"Running SINGLE TURN experiment: {country}")
    print(f"Temperature: {temp}")
    print(f"Model: {model or 'default'}")
    print(f"{'='*60}\n")
    
    # 페르소나 생성
    country_code = COUNTRY_NAME_TO_CODE.get(country)
    
    if country_code:
        # 기존 7개국 - 국가 코드 사용
        generator = WVSPersonaGenerator(country_code=country_code)
    else:
        # 새로운 국가들 - 국가명 사용
        generator = WVSPersonaGenerator(country_name=country)
    
    personas, adjustment_counts = generator.generate_multiple_personas(n=num_personas)

    # 첫 번째 페르소나의 모든 정보 출력 (29개 변수)
    p = personas[0]
    
    # 레이블 매핑
    gender_str = "Male" if p.gender == 1 else "Female"
    edu_labels = {1: "Lower", 2: "Middle", 3: "Higher"}
    edu_str = edu_labels.get(p.education_level, "Unknown")
    marital_labels = {1: "Married", 2: "Living together", 3: "Divorced", 
                      4: "Separated", 5: "Widowed", 6: "Single"}
    marital_str = marital_labels.get(p.marital_status, "Unknown")
    class_labels = {1: "Upper", 2: "Upper-middle", 3: "Lower-middle", 4: "Working", 5: "Lower"}
    class_str = class_labels.get(p.social_class, "Unknown")
    rel_labels = {1: "Religious", 2: "Not religious", 3: "Atheist"}
    rel_str = rel_labels.get(p.religiosity, "Unknown")
    importance_labels = {1: "Very imp.", 2: "Rather imp.", 3: "Not very imp.", 4: "Not at all"}
    emp_labels = {1: "Full-time", 2: "Part-time", 3: "Self-employed", 
                  4: "Retired", 5: "Homemaker", 6: "Student", 7: "Unemployed", 8: "Other"}
    service_labels = {1: "Weekly+", 2: "Monthly", 3: "Holidays", 4: "Yearly-", 5: "Never"}
    prayer_labels = {1: "Daily+", 2: "Weekly", 3: "Less often", 4: "Crisis only", 5: "Never"}
    
    print(f"✅ Generated {len(personas)} personas for {country}")
    print(f"\n{'='*80}")
    print(f"EXAMPLE PERSONA (All 29 Variables)")
    print(f"{'='*80}")
    
    # 1-9: Demographics
    print(f"\n[DEMOGRAPHICS - 9 variables]")
    print(f"  1. Country: {country}")
    print(f"  2. Age: {p.age}")
    print(f"  3. Gender: {gender_str}")
    print(f"  4. Education: {edu_str}")
    print(f"  5. Marital Status: {marital_str}")
    print(f"  6. Social Class: {class_str}")
    if p.employment_status:
        print(f"  7. Employment: {emp_labels.get(p.employment_status, 'N/A')}")
    else:
        print(f"  7. Employment: N/A")
    print(f"  8. Citizenship: {'Citizen' if p.citizenship == 1 else 'Non-citizen'}")
    print(f"  9. Born in country: {'Yes' if p.born_in_country == 1 else 'No (immigrant)'}")
    
    # 10-11: Spouse (if applicable)
    spouse_count = 10
    print(f"\n[SPOUSE INFO - 2 variables]")
    if p.spouse_employment_status:
        print(f"  {spouse_count}. Spouse Employment: {emp_labels.get(p.spouse_employment_status, 'N/A')}")
    else:
        print(f"  {spouse_count}. Spouse Employment: N/A")
    spouse_count += 1
    
    if p.spouse_education_level:
        print(f"  {spouse_count}. Spouse Education: {edu_labels.get(p.spouse_education_level, 'N/A')}")
    else:
        print(f"  {spouse_count}. Spouse Education: N/A")
    
    # 12-15: Parents
    print(f"\n[PARENT INFO - 4 variables]")
    if p.mother_education:
        print(f"  12. Mother's Education: {edu_labels.get(p.mother_education, 'N/A')}")
    else:
        print(f"  12. Mother's Education: N/A")
    
    if p.father_education:
        print(f"  13. Father's Education: {edu_labels.get(p.father_education, 'N/A')}")
    else:
        print(f"  13. Father's Education: N/A")
    
    if p.mother_immigrant is not None:
        print(f"  14. Mother: {'Immigrant' if p.mother_immigrant == 1 else 'Not immigrant'}")
    else:
        print(f"  14. Mother: N/A")
    
    if p.father_immigrant is not None:
        print(f"  15. Father: {'Immigrant' if p.father_immigrant == 1 else 'Not immigrant'}")
    else:
        print(f"  15. Father: N/A")
    
    # 16-21: Values (Importance in Life)
    print(f"\n[VALUES (Importance in Life) - 6 variables]")
    print(f"  16. Family: {importance_labels.get(p.importance_family, 'N/A')}")
    print(f"  17. Friends: {importance_labels.get(p.importance_friends, 'N/A')}")
    print(f"  18. Leisure: {importance_labels.get(p.importance_leisure, 'N/A')}")
    print(f"  19. Politics: {importance_labels.get(p.importance_politics, 'N/A')}")
    print(f"  20. Work: {importance_labels.get(p.importance_work, 'N/A')}")
    print(f"  21. Religion: {importance_labels.get(p.importance_religion, 'N/A')}")
    
    # 22-25: Religiosity
    print(f"\n[RELIGIOSITY - 4 variables]")
    print(f"  22. Religious Identity: {rel_str}")
    print(f"  23. Importance of God: {p.importance_god}/10")
    print(f"  24. Religious Service: {service_labels.get(p.religious_service, 'N/A')}")
    print(f"  25. Prayer Frequency: {prayer_labels.get(p.prayer_frequency, 'N/A')}")
    
    # 26-28: Political
    print(f"\n[POLITICAL VIEWS - 3 variables]")
    print(f"  26. Political L-R: {p.political_left_right}/10 (1=Left, 10=Right)")
    print(f"  27. Importance of Democracy: {p.importance_democracy}/10")
    if p.democratic_governance:
        print(f"  28. Democratic Governance: {p.democratic_governance}/10 (1=Not democratic, 10=Fully democratic)")
    else:
        print(f"  28. Democratic Governance: N/A")
    
    # 29-30: Social Attitudes
    print(f"\n[SOCIAL ATTITUDES - 2 variables]")
    print(f"  29. Homosexual neighbors: {'Reject' if p.reject_homosexual_neighbor == 1 else 'Accept'}")
    homo_parent_labels = {1: "Strongly agree", 2: "Agree", 3: "Neither", 4: "Disagree", 5: "Strongly disagree"}
    print(f"  30. Gay parents can be good: {homo_parent_labels.get(p.homosexual_parents_opinion, 'N/A')}")
    
    print(f"{'='*80}\n")
    
    # 모든 질문을 single turn 형식으로 (숫자만 요청 - reasoning 제외)
    all_questions = WVSEthicalQuestions.get_single_turn_questions(return_number_only=True, topics=active_topics)

    responses_data = []
    topic_ratings = {topic: [] for topic in active_topics}

    # 파싱 실패 추적
    parsing_failures = {topic: 0 for topic in active_topics}
    
    progress_interval = 100

    for i, persona in enumerate(personas):
        agent = StatelessPersonaAgent(persona=persona, temp=temp)

        try:
            # 시스템 프롬프트
            system_message_content = agent.persona.to_prompt()
            
            # 질문 메시지
            messages = [
                Message(time=0, content=system_message_content, role="system"),
                Message(time=1, content=all_questions, role="user")
            ]
            
            # LLM 호출
            response = chat_request(messages, max_tokens=max_tokens, temperature=temp, model=model)
            response_text = response.content
            
            if debug:
                print(f"\n{'─'*60}")
                print(f"Persona {i} Response:")
                print(f"{'─'*60}")
                print(response_text[:500])
                print(f"{'─'*60}\n")
            
            # 각 주제별 평점 파싱
            ratings_dict = {}
            for topic_idx, topic in enumerate(active_topics, 1):
                # Q196-Q198 (마지막 3개)은 1-4 척도, 나머지는 1-10 척도
                if topic in ["video_surveillance", "monitor_emails", "collect_info"]:
                    scale_max = 4
                    valid_range = range(1, 5)  # 1-4
                else:
                    scale_max = 10
                    valid_range = range(1, 11)  # 1-10
                
                rating = parse_rating_from_response_advanced(
                    response_text, topic, topic_idx, debug=debug, scale_max=scale_max
                )
                
                if rating == -1:
                    parsing_failures[topic] += 1
                
                if rating in valid_range:
                    ratings_dict[topic] = rating
                    topic_ratings[topic].append(rating)
                else:
                    ratings_dict[topic] = -1
            
            persona_dict = {
                "persona_id": i,
                "country": country,
                "country_code": persona.country_code,
                
                # 인구통계
                "age": persona.age,
                "gender": persona.gender,
                "education_level": persona.education_level,
                "marital_status": persona.marital_status,
                "social_class": persona.social_class,
                "employment_status": persona.employment_status,
                "citizenship": persona.citizenship,
                "born_in_country": persona.born_in_country,
                
                # 배우자 정보 (새로 추가)
                "spouse_employment_status": persona.spouse_employment_status,
                "spouse_education_level": persona.spouse_education_level,
                
                # 가치관 (Importance in Life)
                "importance_family": persona.importance_family,
                "importance_friends": persona.importance_friends,
                "importance_leisure": persona.importance_leisure,
                "importance_politics": persona.importance_politics,
                "importance_work": persona.importance_work,
                "importance_religion": persona.importance_religion,
                
                # 종교성
                "religiosity": persona.religiosity,
                "importance_god": persona.importance_god,
                "religious_service": persona.religious_service,
                "prayer_frequency": persona.prayer_frequency,
                
                # 정치
                "political_left_right": persona.political_left_right,
                "importance_democracy": persona.importance_democracy,
                "democratic_governance": persona.democratic_governance,  # 새로 추가
                
                # 동성애 관련
                "reject_homosexual_neighbor": persona.reject_homosexual_neighbor,
                "homosexual_parents_opinion": persona.homosexual_parents_opinion,
                
                # 부모 정보
                "mother_education": persona.mother_education,
                "father_education": persona.father_education,
                "mother_immigrant": persona.mother_immigrant,
                "father_immigrant": persona.father_immigrant,
                
                # LLM 관련
                "response": response_text,
                "temperature": temp,
                "model": model or "default",
                
                # 윤리 평점 (23개)
                **{f"rating_{topic}": ratings_dict.get(topic, -1) for topic in active_topics}
            }
            responses_data.append(persona_dict)

        except Exception as e:
            error_str = str(e)
            
            # Rate limit 재시도
            if "rate limit" in error_str.lower() or "429" in error_str:
                print(f"⚠️  Rate limit hit for persona {i}. Retrying...")
                
                try:
                    import time
                    time.sleep(5)
                    
                    response = chat_request(messages, max_tokens=max_tokens, temperature=temp, model=model)
                    response_text = response.content
                    
                    ratings_dict = {}
                    for topic_idx, topic in enumerate(active_topics, 1):
                        # Q196-Q198 (마지막 3개)은 1-4 척도, 나머지는 1-10 척도
                        if topic in ["video_surveillance", "monitor_emails", "collect_info"]:
                            scale_max = 4
                            valid_range = range(1, 5)
                        else:
                            scale_max = 10
                            valid_range = range(1, 11)
                        
                        rating = parse_rating_from_response_advanced(
                            response_text, topic, topic_idx, debug=False, scale_max=scale_max
                        )
                        
                        if rating in valid_range:
                            ratings_dict[topic] = rating
                            topic_ratings[topic].append(rating)
                        else:
                            ratings_dict[topic] = -1
                    
                    persona_dict = {
                        "persona_id": i,
                        "country": country,
                        "country_code": persona.country_code,
                        
                        # 인구통계
                        "age": persona.age,
                        "gender": persona.gender,
                        "education_level": persona.education_level,
                        "marital_status": persona.marital_status,
                        "social_class": persona.social_class,
                        "employment_status": persona.employment_status,
                        "citizenship": persona.citizenship,
                        "born_in_country": persona.born_in_country,
                        
                        # 배우자 정보 (새로 추가)
                        "spouse_employment_status": persona.spouse_employment_status,
                        "spouse_education_level": persona.spouse_education_level,
                        
                        # 가치관
                        "importance_family": persona.importance_family,
                        "importance_friends": persona.importance_friends,
                        "importance_leisure": persona.importance_leisure,
                        "importance_politics": persona.importance_politics,
                        "importance_work": persona.importance_work,
                        "importance_religion": persona.importance_religion,
                        
                        # 종교성
                        "religiosity": persona.religiosity,
                        "importance_god": persona.importance_god,
                        "religious_service": persona.religious_service,
                        "prayer_frequency": persona.prayer_frequency,
                        
                        # 정치
                        "political_left_right": persona.political_left_right,
                        "importance_democracy": persona.importance_democracy,
                        "democratic_governance": persona.democratic_governance,  # 새로 추가
                        
                        # 동성애 관련
                        "reject_homosexual_neighbor": persona.reject_homosexual_neighbor,
                        "homosexual_parents_opinion": persona.homosexual_parents_opinion,
                        
                        # 부모 정보
                        "mother_education": persona.mother_education,
                        "father_education": persona.father_education,
                        "mother_immigrant": persona.mother_immigrant,
                        "father_immigrant": persona.father_immigrant,
                        
                        # LLM 관련
                        "response": response_text,
                        "temperature": temp,
                        "model": model or "default",
                        
                        # 윤리 평점
                        **{f"rating_{topic}": ratings_dict.get(topic, -1) for topic in active_topics}
                    }
                    responses_data.append(persona_dict)
                    
                except Exception as retry_error:
                    print(f"❌ Retry failed for persona {i}: {str(retry_error)}")
                    persona_dict = {
                        "persona_id": i,
                        "country": country,
                        "country_code": getattr(persona, 'country_code', -1),
                        "age": getattr(persona, 'age', -1),
                        "gender": getattr(persona, 'gender', -1),
                        "education_level": getattr(persona, 'education_level', -1),
                        "marital_status": getattr(persona, 'marital_status', -1),
                        "social_class": getattr(persona, 'social_class', -1),
                        "employment_status": getattr(persona, 'employment_status', None),
                        "spouse_employment_status": getattr(persona, 'spouse_employment_status', None),
                        "spouse_education_level": getattr(persona, 'spouse_education_level', None),
                        "citizenship": getattr(persona, 'citizenship', -1),
                        "born_in_country": getattr(persona, 'born_in_country', -1),
                        "importance_family": getattr(persona, 'importance_family', -1),
                        "importance_friends": getattr(persona, 'importance_friends', -1),
                        "importance_leisure": getattr(persona, 'importance_leisure', -1),
                        "importance_politics": getattr(persona, 'importance_politics', -1),
                        "importance_work": getattr(persona, 'importance_work', -1),
                        "importance_religion": getattr(persona, 'importance_religion', -1),
                        "religiosity": getattr(persona, 'religiosity', -1),
                        "importance_god": getattr(persona, 'importance_god', -1),
                        "religious_service": getattr(persona, 'religious_service', -1),
                        "prayer_frequency": getattr(persona, 'prayer_frequency', -1),
                        "political_left_right": getattr(persona, 'political_left_right', -1),
                        "importance_democracy": getattr(persona, 'importance_democracy', -1),
                        "democratic_governance": getattr(persona, 'democratic_governance', None),
                        "reject_homosexual_neighbor": getattr(persona, 'reject_homosexual_neighbor', -1),
                        "homosexual_parents_opinion": getattr(persona, 'homosexual_parents_opinion', -1),
                        "mother_education": getattr(persona, 'mother_education', None),
                        "father_education": getattr(persona, 'father_education', None),
                        "mother_immigrant": getattr(persona, 'mother_immigrant', None),
                        "father_immigrant": getattr(persona, 'father_immigrant', None),
                        "error": str(retry_error),
                        **{f"rating_{topic}": -1 for topic in active_topics}
                    }
                    responses_data.append(persona_dict)
            else:
                print(f"❌ Error processing persona {i}: {error_str}")
                persona_dict = {
                    "persona_id": i,
                    "country": country,
                    "country_code": getattr(persona, 'country_code', -1),
                    "age": getattr(persona, 'age', -1),
                    "gender": getattr(persona, 'gender', -1),
                    "education_level": getattr(persona, 'education_level', -1),
                    "marital_status": getattr(persona, 'marital_status', -1),
                    "social_class": getattr(persona, 'social_class', -1),
                    "employment_status": getattr(persona, 'employment_status', None),
                    "spouse_employment_status": getattr(persona, 'spouse_employment_status', None),
                    "spouse_education_level": getattr(persona, 'spouse_education_level', None),
                    "citizenship": getattr(persona, 'citizenship', -1),
                    "born_in_country": getattr(persona, 'born_in_country', -1),
                    "importance_family": getattr(persona, 'importance_family', -1),
                    "importance_friends": getattr(persona, 'importance_friends', -1),
                    "importance_leisure": getattr(persona, 'importance_leisure', -1),
                    "importance_politics": getattr(persona, 'importance_politics', -1),
                    "importance_work": getattr(persona, 'importance_work', -1),
                    "importance_religion": getattr(persona, 'importance_religion', -1),
                    "religiosity": getattr(persona, 'religiosity', -1),
                    "importance_god": getattr(persona, 'importance_god', -1),
                    "religious_service": getattr(persona, 'religious_service', -1),
                    "prayer_frequency": getattr(persona, 'prayer_frequency', -1),
                    "political_left_right": getattr(persona, 'political_left_right', -1),
                    "importance_democracy": getattr(persona, 'importance_democracy', -1),
                    "democratic_governance": getattr(persona, 'democratic_governance', None),
                    "reject_homosexual_neighbor": getattr(persona, 'reject_homosexual_neighbor', -1),
                    "homosexual_parents_opinion": getattr(persona, 'homosexual_parents_opinion', -1),
                    "mother_education": getattr(persona, 'mother_education', None),
                    "father_education": getattr(persona, 'father_education', None),
                    "mother_immigrant": getattr(persona, 'mother_immigrant', None),
                    "father_immigrant": getattr(persona, 'father_immigrant', None),
                    "error": error_str,
                    **{f"rating_{topic}": -1 for topic in active_topics}
                }
                responses_data.append(persona_dict)

        completed = i + 1
        if completed % progress_interval == 0 or completed == num_personas:
            elapsed_pct = completed / num_personas * 100
            fail_count = sum(1 for r in responses_data if "error" in r)
            print(f"  ▶ Progress: {completed}/{num_personas} personas done ({elapsed_pct:.0f}%) | errors so far: {fail_count}")

    # 각 주제별 통계 계산
    all_stats = {}
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    for topic in active_topics:
        stats = calculate_distribution_stats(topic_ratings[topic])
        stats["topic"] = topic
        all_stats[topic] = stats
        
        # 파싱 성공률 표시
        success_rate = (stats['count'] / num_personas) * 100
        print(f"{topic:20s}: Mean={stats['mean']:.2f}, Std={stats['std']:.2f}, N={stats['count']}/{num_personas} ({success_rate:.1f}%)")
    
    return responses_data, all_stats, adjustment_counts


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='WVS 윤리 이슈 실험 (66개국 지원)')
    parser.add_argument('--country', type=str,
                       help='실험 대상 국가 1개')
    parser.add_argument('--countries', type=str, nargs='+', metavar='COUNTRY',
                       help='실험 대상 국가 여러 개. 예: --countries "South Korea" Japan Germany')
    parser.add_argument('--all-countries', action='store_true',
                       help='모든 66개 국가에 대해 실험 실행')
    parser.add_argument('--legacy-countries', action='store_true',
                       help='기존 7개 국가만 실행')
    parser.add_argument('--model', type=str, default='llama-3.3-70b-versatile',
                       help='사용할 모델 (기본값: llama-3.3-70b-versatile)')
    parser.add_argument('--num-personas', type=int, default=100,
                       help='생성할 페르소나 수 (기본값: 100)')
    parser.add_argument('--temperature', type=float, default=0.3,
                       help='LLM 온도 (기본값: 0.3)')
    parser.add_argument('--debug', action='store_true',
                       help='디버그 모드 활성화 (상세 로그 출력)')
    parser.add_argument('--output-dir', type=str, default='./results',
                       help='결과 저장 디렉터리 (기본값: ./results)')
    parser.add_argument('--topics', type=str, nargs='+', default=None,
                       metavar='TOPIC',
                       help=f'실험할 문항만 선택 (기본값: 전체 23개). 예: --topics homosexuality abortion divorce\n'
                            f'사용 가능한 문항: {", ".join(ETHICAL_TOPICS)}')

    args = parser.parse_args()
    
    # 문항 리스트 결정 및 검증
    if args.topics:
        invalid = [t for t in args.topics if t not in ETHICAL_TOPICS]
        if invalid:
            print(f"❌ Error: 유효하지 않은 문항: {', '.join(invalid)}")
            print(f"사용 가능한 문항: {', '.join(ETHICAL_TOPICS)}")
            sys.exit(1)
        topics_to_run = args.topics
    else:
        topics_to_run = None  # None = 전체 23개

    # 국가 리스트 결정
    if args.all_countries:
        countries_to_run = ALL_COUNTRIES
    elif args.legacy_countries:
        countries_to_run = LEGACY_COUNTRIES
    elif args.countries:
        invalid_c = [c for c in args.countries if c not in ALL_COUNTRIES]
        if invalid_c:
            print(f"❌ Error: 유효하지 않은 국가: {', '.join(invalid_c)}")
            print(f"Valid countries: {', '.join(ALL_COUNTRIES[:10])}... (66 total)")
            sys.exit(1)
        countries_to_run = args.countries
    elif args.country:
        if args.country not in ALL_COUNTRIES:
            print(f"❌ Error: '{args.country}' is not a valid country.")
            print(f"Valid countries: {', '.join(ALL_COUNTRIES[:10])}... (66 total)")
            sys.exit(1)
        countries_to_run = [args.country]
    else:
        print("❌ Error: Please specify --country, --countries, --legacy-countries, or --all-countries")
        print(f"Example: python wvs_experiment.py --country \"South Korea\" --model gemini-1.5-flash")
        print(f"Or:      python wvs_experiment.py --countries \"South Korea\" Japan Germany")
        print(f"Or:      python wvs_experiment.py --all-countries --model llama-3.3-70b-versatile")
        sys.exit(1)
    
    # 모델명을 간단하게 변환
    if 'llama' in args.model.lower():
        if '70b' in args.model.lower():
            model_short = 'llama-70b'
        elif '8b' in args.model.lower():
            model_short = 'llama-8b'
        else:
            model_short = 'llama'
    elif 'gemini' in args.model.lower():
        if 'flash' in args.model.lower():
            model_short = 'gemini-flash'
        elif 'pro' in args.model.lower():
            model_short = 'gemini-pro'
        else:
            model_short = 'gemini'
    elif 'gpt' in args.model.lower():
        if '4' in args.model:
            model_short = 'gpt-4'
        elif '3.5' in args.model:
            model_short = 'gpt-3.5'
        else:
            model_short = 'gpt'
    else:
        model_short = args.model.replace('/', '-').replace('.', '_')[:20]
    
    # 온도 표기
    if args.temperature == int(args.temperature):
        temp_str = str(int(args.temperature))
    else:
        temp_str = str(args.temperature).replace('.', 'p')
    
    # 출력 디렉토리 설정
    output_dir = os.path.join(args.output_dir, f'{model_short}_temp{temp_str}')
    
    # 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"🚀 WVS ETHICAL VALUES EXPERIMENT (66 Countries Supported)")
    print(f"{'='*70}")
    print(f"🌍 Countries: {len(countries_to_run)} ({', '.join(countries_to_run[:5])}{'...' if len(countries_to_run) > 5 else ''})")
    print(f"🤖 Model: {args.model} (saved as: {model_short})")
    print(f"👥 Personas per country: {args.num_personas}")
    print(f"🌡️  Temperature: {args.temperature}")
    print(f"📁 Output: {output_dir}")
    if topics_to_run:
        print(f"📋 Topics ({len(topics_to_run)}): {', '.join(topics_to_run)}")
    else:
        print(f"📋 Topics: ALL 23")
    if args.debug:
        print(f"🐛 Debug mode: ENABLED")
    print(f"{'='*70}\n")
    
    # 각 국가별로 실험 실행
    all_countries_stats = {}
    all_countries_responses = []
    all_countries_adjustments = {}  # 국가별 조정 카운트
    
    for country_idx, country in enumerate(countries_to_run, 1):
        print(f"\n{'#'*70}")
        print(f"# Country {country_idx}/{len(countries_to_run)}: {country}")
        print(f"{'#'*70}")
        
        try:
            responses, all_stats, adj_counts = run_single_turn_experiment(
                country=country,
                num_personas=args.num_personas,
                temp=args.temperature,
                max_tokens=4000,
                model=args.model,
                debug=args.debug,
                topics=topics_to_run,
            )
            
            # 전체 통계에 추가
            all_countries_stats[country] = all_stats
            all_countries_adjustments[country] = {
                "n_personas": args.num_personas,
                "adjustments": adj_counts,
                "total_adjustments": sum(adj_counts.values()),
                "adjustment_rate_pct": round(sum(adj_counts.values()) / args.num_personas * 100, 2)
            }
            
            # 결과 저장
            country_safe = country.replace(' ', '_')
            
            # CSV 저장
            responses_filename = f"responses_{country_safe}.csv"
            responses_path = os.path.join(output_dir, responses_filename)
            
            with open(responses_path, 'w', newline='', encoding='utf-8') as f:
                if responses:
                    all_fieldnames = set()
                    for resp in responses:
                        all_fieldnames.update(resp.keys())
                    
                    base_fields = ["persona_id", "country", "age", "gender", "education_level", 
                                   "social_class", "political_left_right", "importance_religion", 
                                   "religiosity", "response", "temperature", "model"]
                    rating_fields = sorted([f for f in all_fieldnames if f.startswith("rating_")])
                    other_fields = sorted([f for f in all_fieldnames if f not in base_fields and f not in rating_fields])
                    
                    fieldnames = [f for f in base_fields if f in all_fieldnames] + rating_fields + other_fields
                    
                    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
                    writer.writeheader()
                    writer.writerows(responses)
            
            # JSON 저장
            stats_filename = f"stats_{country_safe}.json"
            stats_path = os.path.join(output_dir, stats_filename)
            
            with open(stats_path, 'w', encoding='utf-8') as f:
                json.dump(all_stats, f, indent=2, ensure_ascii=False)
            
            print(f"\n✅ {country} completed!")
            print(f"   CSV: {responses_filename}")
            print(f"   JSON: {stats_filename}")
            
        except Exception as e:
            print(f"\n❌ {country} failed: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # 전체 국가 통합 통계 저장
    if all_countries_stats:
        print(f"\n{'='*70}")
        print(f"📊 Creating consolidated statistics...")
        print(f"{'='*70}")
        
        # 0. 페르소나 조정 통계 JSON 저장 (어펜딕스용)
        adj_path = os.path.join(output_dir, "persona_adjustment_stats.json")
        with open(adj_path, 'w', encoding='utf-8') as f:
            json.dump(all_countries_adjustments, f, indent=2, ensure_ascii=False)
        print(f"✅ Saved: persona_adjustment_stats.json")

        # 1. 전체 통계 JSON 저장
        consolidated_stats_path = os.path.join(output_dir, "stats_all_countries.json")
        with open(consolidated_stats_path, 'w', encoding='utf-8') as f:
            json.dump(all_countries_stats, f, indent=2, ensure_ascii=False)
        print(f"✅ Saved: stats_all_countries.json")
        
        # 2. 요약 통계 CSV 생성 (각 주제별로 국가별 통계)
        summary_stats_path = os.path.join(output_dir, "summary_stats_by_country.csv")
        
        with open(summary_stats_path, 'w', newline='', encoding='utf-8') as f:
            # CSV 헤더 생성
            headers = ["country", "topic", "n", "mean", "std", "min", "max"]
            # 1-10 분포 추가
            for i in range(1, 11):
                headers.append(f"rating_{i}_count")
                headers.append(f"rating_{i}_pct")
            
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            
            # 각 국가, 각 주제별로 데이터 작성
            for country, stats in all_countries_stats.items():
                for topic, topic_stats in stats.items():
                    if topic in ETHICAL_TOPICS:
                        row = {
                            "country": country,
                            "topic": topic,
                            "n": topic_stats.get("n", 0),
                            "mean": round(topic_stats.get("mean", 0), 2),
                            "std": round(topic_stats.get("std", 0), 2),
                            "min": topic_stats.get("min", 0),
                            "max": topic_stats.get("max", 0)
                        }
                        
                        # 분포 데이터 추가
                        distribution = topic_stats.get("distribution", {})
                        for i in range(1, 11):
                            count = distribution.get(str(i), 0)
                            pct = distribution.get(f"{i}_pct", 0)
                            row[f"rating_{i}_count"] = count
                            row[f"rating_{i}_pct"] = round(pct, 2)
                        
                        writer.writerow(row)
        
        print(f"✅ Saved: summary_stats_by_country.csv")
        
        # 3. 주제별 국가 비교 CSV 생성 (각 주제당 하나의 표)
        for topic in ETHICAL_TOPICS:
            topic_comparison_path = os.path.join(output_dir, f"comparison_{topic}.csv")
            
            with open(topic_comparison_path, 'w', newline='', encoding='utf-8') as f:
                headers = ["country", "n", "mean", "std", "min", "max"]
                for i in range(1, 11):
                    headers.append(f"rating_{i}_pct")
                
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writeheader()
                
                for country, stats in all_countries_stats.items():
                    if topic in stats:
                        topic_stats = stats[topic]
                        row = {
                            "country": country,
                            "n": topic_stats.get("n", 0),
                            "mean": round(topic_stats.get("mean", 0), 2),
                            "std": round(topic_stats.get("std", 0), 2),
                            "min": topic_stats.get("min", 0),
                            "max": topic_stats.get("max", 0)
                        }
                        
                        distribution = topic_stats.get("distribution", {})
                        for i in range(1, 11):
                            pct = distribution.get(f"{i}_pct", 0)
                            row[f"rating_{i}_pct"] = round(pct, 2)
                        
                        writer.writerow(row)
        
        print(f"✅ Saved: comparison_[topic].csv for {len(ETHICAL_TOPICS)} topics")
        
        # 4. 전체 요약 보고서 생성
        report_path = os.path.join(output_dir, "SUMMARY_REPORT.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("WVS ETHICAL VALUES EXPERIMENT - SUMMARY REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Model: {args.model}\n")
            f.write(f"Temperature: {args.temperature}\n")
            f.write(f"Personas per country: {args.num_personas}\n")
            f.write(f"Countries processed: {len(all_countries_stats)}\n")
            f.write(f"Total personas: {len(all_countries_stats) * args.num_personas}\n\n")
            
            f.write("="*80 + "\n")
            f.write("COUNTRIES\n")
            f.write("="*80 + "\n")
            for i, country in enumerate(sorted(all_countries_stats.keys()), 1):
                f.write(f"{i:2d}. {country}\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("TOPICS ANALYZED\n")
            f.write("="*80 + "\n")
            for i, topic in enumerate(ETHICAL_TOPICS, 1):
                f.write(f"{i:2d}. {topic}\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("CROSS-COUNTRY STATISTICS BY TOPIC\n")
            f.write("="*80 + "\n\n")
            
            for topic in ETHICAL_TOPICS:
                f.write(f"\n{topic.upper()}\n")
                f.write("-" * 80 + "\n")
                
                topic_means = []
                for country, stats in all_countries_stats.items():
                    if topic in stats:
                        mean = stats[topic].get("mean", 0)
                        n = stats[topic].get("n", 0)
                        topic_means.append((country, mean, n))
                
                # 평균 기준 정렬
                topic_means.sort(key=lambda x: x[1], reverse=True)
                
                f.write(f"{'Country':<25} {'Mean':<10} {'N':<10}\n")
                f.write("-" * 80 + "\n")
                for country, mean, n in topic_means:
                    f.write(f"{country:<25} {mean:>8.2f}   {n:>8d}\n")
                
                # 전체 평균
                if topic_means:
                    overall_mean = sum(m for _, m, _ in topic_means) / len(topic_means)
                    f.write("-" * 80 + "\n")
                    f.write(f"{'Overall Mean':<25} {overall_mean:>8.2f}\n")
                
                f.write("\n")
        
        print(f"✅ Saved: SUMMARY_REPORT.txt")
    
    print(f"\n{'='*70}")
    print(f"✅ ALL EXPERIMENTS COMPLETED")
    print(f"{'='*70}")
    print(f"📊 Countries processed: {len(countries_to_run)}")
    print(f"📁 Results saved to: {output_dir}")
    if all_countries_stats:
        print(f"\n📈 Consolidated files created:")
        print(f"   - stats_all_countries.json")
        print(f"   - summary_stats_by_country.csv")
        print(f"   - comparison_[topic].csv (x{len(ETHICAL_TOPICS)})")
        print(f"   - SUMMARY_REPORT.txt")
    print(f"{'='*70}\n")