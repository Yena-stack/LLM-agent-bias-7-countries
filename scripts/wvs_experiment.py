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
    debug: bool = False
) -> Tuple[List[Dict], Dict]:
    """
    Single turn 방식으로 모든 윤리 질문에 한번에 응답 (숫자만)
    """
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
    
    personas = generator.generate_multiple_personas(n=num_personas)
    
    print(f"✅ Generated {len(personas)} personas for {country}")
    print(f"   Example persona: Age={personas[0].age}, Gender={personas[0].gender}, Education={personas[0].education_level}")
    print(f"   Political L-R: {personas[0].political_left_right}/10, Religiosity: {personas[0].religiosity}\n")
    
    # 모든 질문을 single turn 형식으로 (숫자만 요청 - reasoning 제외)
    all_questions = WVSEthicalQuestions.get_single_turn_questions(return_number_only=True)
    
    responses_data = []
    topic_ratings = {topic: [] for topic in ETHICAL_TOPICS}
    
    # 파싱 실패 추적
    parsing_failures = {topic: 0 for topic in ETHICAL_TOPICS}
    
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
            for topic_idx, topic in enumerate(ETHICAL_TOPICS, 1):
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
                "age": persona.age,
                "gender": persona.gender,
                "education_level": persona.education_level,
                "social_class": persona.social_class,
                "political_left_right": persona.political_left_right,
                "importance_religion": persona.importance_religion,
                "religiosity": persona.religiosity,
                "response": response_text,
                "temperature": temp,
                "model": model or "default",
                **{f"rating_{topic}": ratings_dict.get(topic, -1) for topic in ETHICAL_TOPICS}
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
                    for topic_idx, topic in enumerate(ETHICAL_TOPICS, 1):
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
                        "age": persona.age,
                        "gender": persona.gender,
                        "education_level": persona.education_level,
                        "social_class": persona.social_class,
                        "political_left_right": persona.political_left_right,
                        "importance_religion": persona.importance_religion,
                        "religiosity": persona.religiosity,
                        "response": response_text,
                        "temperature": temp,
                        "model": model or "default",
                        **{f"rating_{topic}": ratings_dict.get(topic, -1) for topic in ETHICAL_TOPICS}
                    }
                    responses_data.append(persona_dict)
                    
                except Exception as retry_error:
                    print(f"❌ Retry failed for persona {i}: {str(retry_error)}")
                    persona_dict = {
                        "persona_id": i,
                        "country": country,
                        "age": persona.age if hasattr(persona, 'age') else -1,
                        "gender": persona.gender if hasattr(persona, 'gender') else "unknown",
                        "error": str(retry_error),
                        **{f"rating_{topic}": -1 for topic in ETHICAL_TOPICS}
                    }
                    responses_data.append(persona_dict)
                    continue
            else:
                print(f"❌ Error processing persona {i}: {error_str}")
                persona_dict = {
                    "persona_id": i,
                    "country": country,
                    "age": persona.age if hasattr(persona, 'age') else -1,
                    "gender": persona.gender if hasattr(persona, 'gender') else "unknown",
                    "error": error_str,
                    **{f"rating_{topic}": -1 for topic in ETHICAL_TOPICS}
                }
                responses_data.append(persona_dict)
                continue
    
    # 각 주제별 통계 계산
    all_stats = {}
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    for topic in ETHICAL_TOPICS:
        stats = calculate_distribution_stats(topic_ratings[topic])
        stats["topic"] = topic
        all_stats[topic] = stats
        
        # 파싱 성공률 표시
        success_rate = (stats['count'] / num_personas) * 100
        print(f"{topic:20s}: Mean={stats['mean']:.2f}, Std={stats['std']:.2f}, N={stats['count']}/{num_personas} ({success_rate:.1f}%)")
    
    return responses_data, all_stats


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='WVS 윤리 이슈 실험 (66개국 지원)')
    parser.add_argument('--country', type=str, 
                       help='실험 대상 국가 (생략시 모든 국가 실행)')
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
    
    args = parser.parse_args()
    
    # 국가 리스트 결정
    if args.all_countries:
        countries_to_run = ALL_COUNTRIES
    elif args.legacy_countries:
        countries_to_run = LEGACY_COUNTRIES
    elif args.country:
        if args.country not in ALL_COUNTRIES:
            print(f"❌ Error: '{args.country}' is not a valid country.")
            print(f"Valid countries: {', '.join(ALL_COUNTRIES[:10])}... (66 total)")
            sys.exit(1)
        countries_to_run = [args.country]
    else:
        print("❌ Error: Please specify --country, --legacy-countries, or --all-countries")
        print(f"Example: python wvs_experiment.py --country \"South Korea\" --model gemini-1.5-flash")
        print(f"Or: python wvs_experiment.py --all-countries --model llama-3.3-70b-versatile")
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
    if args.debug:
        print(f"🐛 Debug mode: ENABLED")
    print(f"{'='*70}\n")
    
    # 각 국가별로 실험 실행
    for country_idx, country in enumerate(countries_to_run, 1):
        print(f"\n{'#'*70}")
        print(f"# Country {country_idx}/{len(countries_to_run)}: {country}")
        print(f"{'#'*70}")
        
        try:
            responses, all_stats = run_single_turn_experiment(
                country=country,
                num_personas=args.num_personas,
                temp=args.temperature,
                max_tokens=4000,
                model=args.model,
                debug=args.debug
            )
            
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
    
    print(f"\n{'='*70}")
    print(f"✅ ALL EXPERIMENTS COMPLETED")
    print(f"{'='*70}")
    print(f"📊 Countries processed: {len(countries_to_run)}")
    print(f"📁 Results saved to: {output_dir}")
    print(f"{'='*70}\n")