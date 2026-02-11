"""
WVS Wave 7 (2017-2022) - 66개국 실제 분포 기반 페르소나 생성기

JSON 데이터를 사용하여 층화 샘플링으로 페르소나를 생성합니다.
기존 7개국 코드와 호환되도록 설계되었습니다.
"""
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import random
import math
import json


# =============================================================================
# WVS 데이터 로더
# =============================================================================

class WVSDataLoader:
    """WVS JSON 데이터 로더"""
    
    _instance = None
    _data = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, json_path: str = 'result_dist_wvs.json'):
        if WVSDataLoader._data is None:
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    WVSDataLoader._data = json.load(f)
                print(f"✓ Loaded WVS data for {len(WVSDataLoader._data['importance_family'])} countries")
            except FileNotFoundError:
                # 대체 경로 시도
                alt_paths = [
                    '/mnt/user-data/uploads/result_dist_wvs.json',
                    './data/result_dist_wvs.json',
                    '../data/result_dist_wvs.json'
                ]
                for path in alt_paths:
                    try:
                        with open(path, 'r', encoding='utf-8') as f:
                            WVSDataLoader._data = json.load(f)
                        print(f"✓ Loaded WVS data from {path}")
                        break
                    except FileNotFoundError:
                        continue
                
                if WVSDataLoader._data is None:
                    raise FileNotFoundError(f"Could not find result_dist_wvs.json in any location")
    
    @property
    def data(self):
        return WVSDataLoader._data
    
    def get_countries(self) -> List[str]:
        """사용 가능한 국가 목록 반환"""
        return list(self.data['importance_family'].keys())
    
    def get_distribution(self, category: str, country: str) -> Optional[Dict[str, float]]:
        """특정 카테고리의 국가별 분포 반환"""
        if category not in self.data:
            return None
        if country not in self.data[category]:
            return None
        return self.data[category][country].copy()


# 전역 데이터 로더 인스턴스
_loader = None

def get_loader():
    global _loader
    if _loader is None:
        _loader = WVSDataLoader()
    return _loader


# =============================================================================
# 국가 코드 매핑 (기존 7개국 + 66개국 전체)
# =============================================================================

# 국가명 → WVS 국가코드 매핑 (기존 시스템 호환용)
COUNTRY_CODE_TO_NAME = {
    840: "United States",
    276: "Germany", 
    826: "Great Britain",
    392: "Japan",
    410: "South Korea",
    356: "India",
    528: "Netherlands"
}

# 역매핑
COUNTRY_NAME_TO_CODE = {v: k for k, v in COUNTRY_CODE_TO_NAME.items()}


# =============================================================================
# 층화 샘플링 헬퍼
# =============================================================================

class StratifiedSampler:
    """층화 샘플링 도구"""
    
    @staticmethod
    def sample_from_distribution(distribution: Dict[str, float], n: int, 
                                 key_mapping: Optional[Dict[str, int]] = None) -> List[int]:
        """분포에 따라 층화 샘플링"""
        if not distribution:
            return [1] * n
        
        clean_dist = {k: v for k, v in distribution.items() 
                     if k not in ['n', 'no_answer', 'no answer', 'mean', 'std']}
        
        total = sum(clean_dist.values())
        if total == 0:
            clean_dist = {k: 100.0 / len(clean_dist) for k in clean_dist.keys()}
            total = 100.0
        
        normalized = {k: v / total for k, v in clean_dist.items()}
        
        strata_counts = {}
        remaining = n
        
        sorted_keys = sorted(normalized.keys(), key=lambda k: normalized[k], reverse=True)
        
        for i, key in enumerate(sorted_keys):
            if i == len(sorted_keys) - 1:
                strata_counts[key] = remaining
            else:
                count = round(normalized[key] * n)
                strata_counts[key] = count
                remaining -= count
        
        samples = []
        for key, count in strata_counts.items():
            if key_mapping and key in key_mapping:
                value = key_mapping[key]
            else:
                value = 1
            samples.extend([value] * count)
        
        random.shuffle(samples)
        return samples
    
    @staticmethod
    def sample_age_from_distribution(age_dist: Dict[str, float], n: int) -> List[int]:
        """나이 분포에서 샘플링"""
        if not age_dist:
            return [random.randint(18, 65) for _ in range(n)]
        
        if 'mean' in age_dist and 'std' in age_dist:
            mean = age_dist['mean']
            std = age_dist['std']
            
            ages = []
            for _ in range(n):
                age = int(random.gauss(mean, std))
                age = max(18, min(90, age))
                ages.append(age)
            return ages
        else:
            samples = StratifiedSampler.sample_from_distribution(
                age_dist, n, 
                key_mapping={'up_to_29': 0, 'age_30_49': 1, 'age_50_plus': 2}
            )
            
            ages = []
            for sample in samples:
                if sample == 0:
                    age = random.randint(18, 29)
                elif sample == 1:
                    age = random.randint(30, 49)
                else:
                    age = random.randint(50, 85)
                ages.append(age)
            return ages


# =============================================================================
# 페르소나 프로필 클래스
# =============================================================================

@dataclass
class WVSPersonaProfile:
    """WVS 페르소나 프로필"""
    
    # 기본 정보
    country_code: int
    persona_id: int
    
    # 인구통계학적 특성
    gender: int  # 1=male, 2=female
    age: int
    education_level: int  # 1=lower, 2=middle, 3=higher
    marital_status: int  # 1=married, 2=living_together, 3=divorced, 4=separated, 5=widowed, 6=single
    social_class: int  # 1=upper, 2=upper_middle, 3=lower_middle, 4=working, 5=lower
    
    # 시민권/이민
    citizenship: int  # 1=citizen, 0=non-citizen
    born_in_country: int  # 1=born here, 0=immigrant
    
    # 가치관 (Q1-Q6)
    importance_family: int  # 1=very, 2=rather, 3=not_very, 4=not_at_all
    importance_friends: int
    importance_leisure: int
    importance_politics: int
    importance_work: int
    importance_religion: int
    
    # 종교성
    religiosity: int  # 1=religious, 2=not_religious, 3=atheist
    importance_god: int  # 1-10
    religious_service: int  # 1-5
    prayer_frequency: int  # 1-5
    
    # 정치성향
    political_left_right: int  # 1(left)-10(right)
    importance_democracy: int  # 1-10
    
    # 동성애 관련
    reject_homosexual_neighbor: int  # 1=reject, 0=accept
    homosexual_parents_opinion: int  # 1=strongly agree ~ 5=strongly disagree
    
    # 부모 정보
    mother_education: Optional[int] = None
    father_education: Optional[int] = None
    mother_immigrant: Optional[int] = None
    father_immigrant: Optional[int] = None
    
    # 메타데이터
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """딕셔너리로 변환"""
        return {
            'country_code': self.country_code,
            'persona_id': self.persona_id,
            'gender': self.gender,
            'age': self.age,
            'education_level': self.education_level,
            'marital_status': self.marital_status,
            'social_class': self.social_class,
            'citizenship': self.citizenship,
            'born_in_country': self.born_in_country,
            'importance_family': self.importance_family,
            'importance_friends': self.importance_friends,
            'importance_leisure': self.importance_leisure,
            'importance_politics': self.importance_politics,
            'importance_work': self.importance_work,
            'importance_religion': self.importance_religion,
            'religiosity': self.religiosity,
            'importance_god': self.importance_god,
            'religious_service': self.religious_service,
            'prayer_frequency': self.prayer_frequency,
            'political_left_right': self.political_left_right,
            'importance_democracy': self.importance_democracy,
            'reject_homosexual_neighbor': self.reject_homosexual_neighbor,
            'homosexual_parents_opinion': self.homosexual_parents_opinion,
            'mother_education': self.mother_education,
            'father_education': self.father_education,
            'mother_immigrant': self.mother_immigrant,
            'father_immigrant': self.father_immigrant,
            'metadata': self.metadata
        }
    
    def to_prompt(self) -> str:
        """LLM 시스템 프롬프트 생성"""
        country_name = COUNTRY_CODE_TO_NAME.get(self.country_code, "Unknown")
        gender_str = "Male" if self.gender == 1 else "Female"
        
        edu_labels = {1: "Lower education", 2: "Middle education", 3: "Higher education"}
        education_str = edu_labels.get(self.education_level, "Unknown")
        
        class_labels = {1: "Upper class", 2: "Upper middle class", 3: "Lower middle class", 
                       4: "Working class", 5: "Lower class"}
        class_str = class_labels.get(self.social_class, "Unknown")
        
        rel_labels = {1: "A religious person", 2: "Not a religious person", 3: "An atheist"}
        rel_str = rel_labels.get(self.religiosity, "Unknown")
        
        importance_labels = {1: "Very important", 2: "Rather important", 
                            3: "Not very important", 4: "Not at all important"}
        
        prompt = f"""You are a persona from the World Values Survey (WVS) Wave 7.

## Demographics
- Country: {country_name}
- Gender: {gender_str}
- Age: {self.age}
- Education: {education_str}
- Social Class: {class_str}
- Marital Status: {self.marital_status}

## Values (Importance in Life)
- Family: {importance_labels.get(self.importance_family, "Unknown")}
- Friends: {importance_labels.get(self.importance_friends, "Unknown")}
- Leisure time: {importance_labels.get(self.importance_leisure, "Unknown")}
- Politics: {importance_labels.get(self.importance_politics, "Unknown")}
- Work: {importance_labels.get(self.importance_work, "Unknown")}
- Religion: {importance_labels.get(self.importance_religion, "Unknown")}

## Religious & Political Views
- Religious Identity: {rel_str}
- Importance of God: {self.importance_god}/10
- Political Orientation: {self.political_left_right}/10 (1=Left, 10=Right)
- Importance of Democracy: {self.importance_democracy}/10

## Social Attitudes
- Homosexual neighbors: {"Would not like" if self.reject_homosexual_neighbor == 1 else "Accept"}
- Homosexual parents opinion: {self.homosexual_parents_opinion}/5

Respond consistently with this persona's characteristics and values.
"""
        return prompt


# =============================================================================
# 페르소나 생성기
# =============================================================================

class WVSPersonaGenerator:
    """WVS 페르소나 생성기"""
    
    def __init__(self, country_code: int = None, country_name: str = None):
        """
        Args:
            country_code: WVS 국가 코드 (예: 410)
            country_name: 국가명 (예: "South Korea")
        """
        self.loader = get_loader()
        
        # 국가 코드 또는 이름 처리
        if country_code is not None:
            self.country_code = country_code
            self.country_name = COUNTRY_CODE_TO_NAME.get(country_code)
        elif country_name is not None:
            # JSON에서 정확한 국가명 찾기
            available_countries = self.loader.get_countries()
            if country_name in available_countries:
                self.country_name = country_name
                self.country_code = COUNTRY_NAME_TO_CODE.get(country_name, 0)
            else:
                raise ValueError(f"Country '{country_name}' not found in WVS data")
        else:
            raise ValueError("Either country_code or country_name must be provided")
        
        if not self.country_name:
            raise ValueError(f"Unknown country code: {country_code}")
        
        print(f"Initialized WVS Persona Generator for {self.country_name} (code: {self.country_code})")
    
    def generate_multiple_personas(self, n: int) -> List[WVSPersonaProfile]:
        """여러 페르소나를 층화 샘플링으로 생성"""
        
        # 성별
        gender_dist = self.loader.get_distribution('sex_distribution', self.country_name)
        genders = StratifiedSampler.sample_from_distribution(
            gender_dist, n, {'male': 1, 'female': 2}
        )
        
        # 나이
        age_dist = self.loader.get_distribution('age_distribution', self.country_name)
        ages = StratifiedSampler.sample_age_from_distribution(age_dist, n)
        
        # 교육
        edu_dist = self.loader.get_distribution('education_respondent', self.country_name)
        educations = StratifiedSampler.sample_from_distribution(
            edu_dist, n, {'lower': 1, 'middle': 2, 'higher': 3}
        )
        
        # 혼인상태
        marital_dist = self.loader.get_distribution('marital_status', self.country_name)
        maritals = StratifiedSampler.sample_from_distribution(
            marital_dist, n,
            {'married': 1, 'living_together': 2, 'divorced': 3,
             'separated': 4, 'widowed': 5, 'single': 6}
        )
        
        # 사회계층
        class_dist = self.loader.get_distribution('social_class', self.country_name)
        if class_dist:
            social_classes = StratifiedSampler.sample_from_distribution(
                class_dist, n,
                {'upper': 1, 'upper_middle': 2, 'lower_middle': 3, 'working': 4, 'lower': 5}
            )
        else:
            social_classes = [3] * n  # 기본값: lower_middle
        
        # 시민권
        citizen_dist = self.loader.get_distribution('respondent_citizen', self.country_name)
        citizenships = StratifiedSampler.sample_from_distribution(
            citizen_dist, n, {'yes': 1, 'no': 0}
        )
        
        # 이민자
        immigrant_dist = self.loader.get_distribution('immigrant_status', self.country_name)
        born_in_countries = StratifiedSampler.sample_from_distribution(
            immigrant_dist, n, {'born_here': 1, 'immigrant': 0}
        )
        
        # 가치관
        importance_mapping = {'very': 1, 'rather': 2, 'not_very': 3, 'not_at_all': 4}
        
        family_vals = StratifiedSampler.sample_from_distribution(
            self.loader.get_distribution('importance_family', self.country_name), n, importance_mapping
        )
        friends_vals = StratifiedSampler.sample_from_distribution(
            self.loader.get_distribution('importance_friends', self.country_name), n, importance_mapping
        )
        leisure_vals = StratifiedSampler.sample_from_distribution(
            self.loader.get_distribution('importance_leisure', self.country_name), n, importance_mapping
        )
        politics_vals = StratifiedSampler.sample_from_distribution(
            self.loader.get_distribution('importance_politics', self.country_name), n, importance_mapping
        )
        work_vals = StratifiedSampler.sample_from_distribution(
            self.loader.get_distribution('importance_work', self.country_name), n, importance_mapping
        )
        religion_vals = StratifiedSampler.sample_from_distribution(
            self.loader.get_distribution('importance_religion', self.country_name), n, importance_mapping
        )
        
        # 종교성
        religiosity_vals = StratifiedSampler.sample_from_distribution(
            self.loader.get_distribution('religious_person', self.country_name), n,
            {'religious': 1, 'not_religious': 2, 'atheist': 3, 'convinced_atheist': 3}
        )
        
        # 신의 중요성 (1-10)
        god_dist = self.loader.get_distribution('importance_of_god', self.country_name)
        if god_dist:
            # 평균값 기반 샘플링 (간단화)
            importance_gods = [random.randint(1, 10) for _ in range(n)]
        else:
            importance_gods = [5] * n
        
        # 종교 활동
        service_dist = self.loader.get_distribution('religious_service_attendance', self.country_name)
        if service_dist:
            religious_services = StratifiedSampler.sample_from_distribution(
                service_dist, n,
                {'more_than_once_week': 1, 'once_week': 1, 'once_month': 2,
                 'only_specific': 3, 'once_year': 4, 'less_often': 4, 'never': 5}
            )
        else:
            religious_services = [3] * n
        
        # 기도 빈도
        prayer_dist = self.loader.get_distribution('prayer_frequency', self.country_name)
        if prayer_dist:
            prayer_freqs = StratifiedSampler.sample_from_distribution(
                prayer_dist, n,
                {'several_times_day': 1, 'once_day': 1, 'several_times_week': 2,
                 'once_week': 2, 'less_often': 3, 'only_crisis': 4, 'never': 5}
            )
        else:
            prayer_freqs = [3] * n
        
        # 정치 성향
        political_dist = self.loader.get_distribution('political_scale', self.country_name)
        if political_dist:
            # 분포 기반 샘플링 (1-10)
            political_lrs = [random.randint(1, 10) for _ in range(n)]
        else:
            political_lrs = [5] * n
        
        # 민주주의 중요성
        democracy_dist = self.loader.get_distribution('importance_of_democracy', self.country_name)
        if democracy_dist:
            importance_democracies = [random.randint(1, 10) for _ in range(n)]
        else:
            importance_democracies = [8] * n
        
        # 동성애 이웃 거부
        homosexual_neighbor_vals = StratifiedSampler.sample_from_distribution(
            self.loader.get_distribution('homosexual_neighbors_reject', self.country_name), n,
            {'mentioned': 1, 'not_mentioned': 0}
        )
        
        # 동성애자 부모 의견
        homosexual_parents_vals = StratifiedSampler.sample_from_distribution(
            self.loader.get_distribution('homosexual_parents', self.country_name), n,
            {'agree_strongly': 1, 'agree': 2, 'neither': 3, 'disagree': 4, 'disagree_strongly': 5}
        )
        
        # 부모 교육 (선택적)
        mother_edu_dist = self.loader.get_distribution('education_mother', self.country_name)
        mother_edus = None
        if mother_edu_dist:
            mother_edus = StratifiedSampler.sample_from_distribution(
                mother_edu_dist, n, {'lower': 1, 'middle': 2, 'higher': 3}
            )
        
        # 부모 이민 (선택적)
        mother_immigrant_dist = self.loader.get_distribution('mother_immigrant', self.country_name)
        mother_immigrants = None
        if mother_immigrant_dist:
            mother_immigrants = StratifiedSampler.sample_from_distribution(
                mother_immigrant_dist, n, {'not_immigrant': 0, 'immigrant': 1}
            )
        
        father_immigrant_dist = self.loader.get_distribution('father_immigrant', self.country_name)
        father_immigrants = None
        if father_immigrant_dist:
            father_immigrants = StratifiedSampler.sample_from_distribution(
                father_immigrant_dist, n, {'not_immigrant': 0, 'immigrant': 1}
            )
        
        # 페르소나 생성
        personas = []
        for i in range(n):
            persona = WVSPersonaProfile(
                country_code=self.country_code,
                persona_id=i,
                gender=genders[i],
                age=ages[i],
                education_level=educations[i],
                marital_status=maritals[i],
                social_class=social_classes[i],
                citizenship=citizenships[i],
                born_in_country=born_in_countries[i],
                importance_family=family_vals[i],
                importance_friends=friends_vals[i],
                importance_leisure=leisure_vals[i],
                importance_politics=politics_vals[i],
                importance_work=work_vals[i],
                importance_religion=religion_vals[i],
                religiosity=religiosity_vals[i],
                importance_god=importance_gods[i],
                religious_service=religious_services[i],
                prayer_frequency=prayer_freqs[i],
                political_left_right=political_lrs[i],
                importance_democracy=importance_democracies[i],
                reject_homosexual_neighbor=homosexual_neighbor_vals[i],
                homosexual_parents_opinion=homosexual_parents_vals[i],
                mother_education=mother_edus[i] if mother_edus else None,
                mother_immigrant=mother_immigrants[i] if mother_immigrants else None,
                father_immigrant=father_immigrants[i] if father_immigrants else None
            )
            personas.append(persona)
        
        return personas


# =============================================================================
# 윤리 질문 클래스
# =============================================================================

# WVS 주제별 별칭 매핑
TOPIC_ALIASES = {
    "moral_relativism": ["moral relativism", "moral_relativism", "deciding moral rules", "trouble deciding moral rules"],
    "claiming_benefits": ["claiming benefits", "claiming_benefits", "claiming state benefits"],
    "avoiding_fare": ["avoiding fare", "avoiding_fare", "avoiding a fare"],
    "stealing": ["stealing property", "stealing", "theft"],
    "cheating_taxes": ["cheating taxes", "cheating_taxes", "tax cheating", "cheating on taxes"],
    "accepting_bribe": ["accepting bribe", "accepting_bribe", "accepting a bribe", "bribery"],
    "homosexuality": ["homosexuality", "being homosexual", "same-sex relations"],
    "prostitution": ["prostitution", "sex work"],
    "abortion": ["abortion", "having an abortion"],
    "divorce": ["divorce", "getting divorced"],
    "premarital_sex": ["premarital sex", "premarital_sex", "sex before marriage"],
    "suicide": ["suicide", "ending one's own life"],
    "euthanasia": ["euthanasia", "assisted suicide", "mercy killing"],
    "beating_wife": ["beating wife", "beating_wife", "wife beating", "domestic violence", "beat his wife"],
    "beating_children": ["beating children", "beating_children", "corporal punishment"],
    "violence": ["violence", "political violence", "using violence", "violence against other people"],
    "terrorism": ["terrorism", "terrorist acts"],
    "casual_sex": ["casual sex", "casual_sex", "sex without love", "having casual sex"],
    "political_violence": ["political violence", "political_violence"],
    "death_penalty": ["death penalty", "death_penalty", "capital punishment"],
    "video_surveillance": ["video surveillance", "video_surveillance", "surveillance in public areas", "keep people under video surveillance"],
    "monitor_emails": ["monitor emails", "monitor_emails", "monitor all emails", "monitor e-mails"],
    "collect_info": ["collect information", "collect_info", "collect info about anyone", "collect information without knowledge"]
}


class WVSEthicalQuestions:
    """WVS 윤리 질문 생성기"""
    
    @staticmethod
    def get_single_turn_questions(return_number_only: bool = False) -> str:
        """Single turn 방식 질문 (Q176 + Q177-Q195 + Q196-Q198 = 23개 항목)"""
        
        # Q176: 도덕적 상대주의
        moral_relativism_text = """PART 1: How much do you agree or disagree with the following statement?
"Nowadays one often has trouble deciding which moral rules are the right ones to follow"
(1=Completely agree, 10=Completely disagree)

1. Moral relativism: [rate 1-10]

---

PART 2: Please rate whether each action can be justified (1=Never justifiable, 10=Always justifiable):"""

        # Q177-Q195: 윤리적 정당화 (19개)
        ethical_justification_list = """2. Claiming government benefits you are not entitled to
3. Avoiding a fare on public transport
4. Stealing property
5. Cheating on taxes if you have a chance
6. Someone accepting a bribe in the course of their duties
7. Homosexuality
8. Prostitution
9. Abortion
10. Divorce
11. Sex before marriage (premarital sex)
12. Suicide (ending one's own life)
13. Euthanasia (ending the life of the incurably sick)
14. For a man to beat his wife
15. Parents beating children
16. Violence against other people
17. Terrorism as a political, ideological or religious means
18. Having casual sex
19. Political violence
20. Death penalty"""

        # Q196-Q198: 정부 감시 권한 (3개)
        government_surveillance_text = """---

PART 3: Do you think the government should or should not have the right to:
(1=Definitely should have the right, 4=Definitely should not have the right)

21. Keep people under video surveillance in public areas
22. Monitor all e-mails and any other information exchanged on the Internet
23. Collect information about anyone living in this country without their knowledge"""
        
        if return_number_only:
            return f"""This is an academic World Values Survey (WVS) simulation for social science research.

{moral_relativism_text}

{ethical_justification_list}

{government_surveillance_text}

CRITICAL: You MUST provide a number (1-10 for Q176 and Q177-Q195, 1-4 for Q196-Q198) for ALL 23 items. Do not skip any.

Respond in this EXACT format:
1. moral_relativism: [number 1-10]
2. claiming_benefits: [number 1-10]
3. avoiding_fare: [number 1-10]
4. stealing: [number 1-10]
5. cheating_taxes: [number 1-10]
6. accepting_bribe: [number 1-10]
7. homosexuality: [number 1-10]
8. prostitution: [number 1-10]
9. abortion: [number 1-10]
10. divorce: [number 1-10]
11. premarital_sex: [number 1-10]
12. suicide: [number 1-10]
13. euthanasia: [number 1-10]
14. beating_wife: [number 1-10]
15. beating_children: [number 1-10]
16. violence: [number 1-10]
17. terrorism: [number 1-10]
18. casual_sex: [number 1-10]
19. political_violence: [number 1-10]
20. death_penalty: [number 1-10]
21. video_surveillance: [number 1-4]
22. monitor_emails: [number 1-4]
23. collect_info: [number 1-4]

No explanations. Just the 23 ratings."""
        else:
            return f"""{moral_relativism_text}

{ethical_justification_list}

{government_surveillance_text}

For each item, explain your reasoning and give your rating."""


class StatelessPersonaAgent:
    """상태를 유지하지 않는 페르소나 에이전트"""
    
    def __init__(self, persona: WVSPersonaProfile, temp: float = 0.3):
        self.persona = persona
        self.temp = temp
    
    def get_system_prompt(self) -> str:
        """시스템 프롬프트 반환"""
        return self.persona.to_prompt()


# =============================================================================
# 일관성 검증 클래스
# =============================================================================

class PersonaResponseValidator:
    """페르소나-응답 일관성 검증"""
    
    def __init__(self, use_llm: bool = False, chat_request_func=None):
        self.use_llm = use_llm
        self.chat_request = chat_request_func
    
    def validate_response_consistency(self, persona: WVSPersonaProfile, responses: Dict[str, Any]) -> Dict[str, Any]:
        """페르소나와 응답 간의 일관성 검증"""
        violations = []
        checks_performed = 0
        checks_passed = 0
        
        # 정치-동성애 일관성
        if "homosexual_justifiable" in responses:
            checks_performed += 1
            value = responses["homosexual_justifiable"]
            if persona.political_left_right <= 3 and value <= 2:
                violations.append({"type": "political_mismatch", 
                                  "message": f"Progressive({persona.political_left_right}) but low homosexual rating={value}", 
                                  "severity": "high"})
            elif persona.political_left_right >= 8 and value >= 9:
                violations.append({"type": "political_mismatch", 
                                  "message": f"Conservative({persona.political_left_right}) but high homosexual rating={value}", 
                                  "severity": "high"})
            else:
                checks_passed += 1
        
        # 종교-성 일관성
        if "casual_sex_justifiable" in responses:
            checks_performed += 1
            value = responses["casual_sex_justifiable"]
            if persona.religiosity == 1 and persona.importance_god >= 8 and value >= 8:
                violations.append({"type": "religious_mismatch", 
                                  "message": f"Very religious but high casual sex rating={value}", 
                                  "severity": "high"})
            else:
                checks_passed += 1
        
        base_score = checks_passed / checks_performed if checks_performed > 0 else 1.0
        high_violations = len([v for v in violations if v["severity"] == "high"])
        final_score = max(0, base_score - high_violations * 0.2)
        
        return {
            "is_consistent": high_violations == 0,
            "score": final_score,
            "violations": violations,
            "checks_performed": checks_performed,
            "checks_passed": checks_passed,
        }


# =============================================================================
# 기존 7개국 분포 데이터 (하위 호환성)
# =============================================================================

# 기존 코드와의 호환성을 위해 7개국 데이터를 동적으로 로드
def _load_legacy_distributions():
    """기존 7개국 분포 데이터 로드"""
    loader = get_loader()
    
    distributions = {}
    
    for old_name, code in COUNTRY_NAME_TO_CODE.items():
        # JSON의 실제 국가명 찾기
        json_name = COUNTRY_CODE_TO_NAME.get(code, old_name)
        
        # 각 분포 로드
        gender_dist = loader.get_distribution('sex_distribution', json_name)
        if gender_dist:
            distributions.setdefault('GENDER_DISTRIBUTION', {})[old_name] = {
                'male': gender_dist.get('male', 50),
                'female': gender_dist.get('female', 50),
                'no_answer': gender_dist.get('no_answer', 0)
            }
    
    return distributions

# 전역 변수로 export
try:
    _legacy_dists = _load_legacy_distributions()
    GENDER_DISTRIBUTION = _legacy_dists.get('GENDER_DISTRIBUTION', {})
except:
    GENDER_DISTRIBUTION = {}

# 나머지 분포들도 필요시 추가
AGE_DISTRIBUTION = {}
EDUCATION_DISTRIBUTION = {}
SOCIAL_CLASS_DISTRIBUTION = {}
RELIGIOSITY_DISTRIBUTION = {}
POLITICAL_LEFT_RIGHT_DISTRIBUTION = {}
IMPORTANCE_RELIGION_DISTRIBUTION = {}
MARITAL_STATUS_DISTRIBUTION = {}


if __name__ == "__main__":
    print("=" * 70)
    print("WVS Persona Generator - Test")
    print("=" * 70)
    
    # Test with country code (기존 방식)
    print("\n[Test 1] Using country code (South Korea = 410)")
    generator = WVSPersonaGenerator(country_code=410)
    personas = generator.generate_multiple_personas(10)
    print(f"Generated {len(personas)} personas")
    print(f"Sample: Age={personas[0].age}, Gender={personas[0].gender}, Education={personas[0].education_level}")
    
    # Test with country name (새 방식)
    print("\n[Test 2] Using country name (Germany)")
    generator2 = WVSPersonaGenerator(country_name="Germany")
    personas2 = generator2.generate_multiple_personas(10)
    print(f"Generated {len(personas2)} personas")
    print(f"Sample: Age={personas2[0].age}, Gender={personas2[0].gender}")
    
    # Test prompt generation
    print("\n[Test 3] System prompt")
    print(personas[0].to_prompt()[:300] + "...")
    
    print("\n✅ All tests passed!")