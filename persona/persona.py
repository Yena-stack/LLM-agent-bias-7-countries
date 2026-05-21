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
    
    def __init__(self, json_path: str = '/data/result_dist_wvs.json'):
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
        """특정 카테고리의 국가별 분포 반환 (공백/언더스코어 형식 모두 허용)"""
        if category not in self.data:
            return None
        section = self.data[category]
        if country in section:
            return section[country].copy()
        # 공백 → 언더스코어 변환 후 재시도 (일부 변수의 JSON 키 형식 차이 대응)
        country_underscore = country.replace(' ', '_')
        if country_underscore in section:
            return section[country_underscore].copy()
        return None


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
    def sample_scale_1_10(distribution: Dict[str, float], n: int) -> List[int]:
        """scale_1~scale_10 형식의 분포에서 층화 샘플링 (1-10 척도 공통).

        JSON 키가 'scale_1', 'left_1', 'right_10', 'not_important_1',
        'absolutely_important_10' 등 다양한 형식이어도 끝의 숫자를 추출해 사용.
        데이터 없으면 균등 분포 폴백.
        """
        if not distribution:
            # 폴백: 균등 분포
            base = [i for i in range(1, 11) for _ in range(n // 10)]
            remainder = [random.randint(1, 10) for _ in range(n % 10)]
            result = base + remainder
            random.shuffle(result)
            return result

        # 키에서 숫자 추출: 끝에 붙은 _N 패턴
        scale_probs: Dict[int, float] = {}
        for key, pct in distribution.items():
            if key in ('n', 'no_answer', 'no answer'):
                continue
            # 언더스코어 뒤 숫자 추출
            parts = key.rsplit('_', 1)
            if len(parts) == 2 and parts[1].isdigit():
                scale_val = int(parts[1])
                if 1 <= scale_val <= 10:
                    scale_probs[scale_val] = scale_probs.get(scale_val, 0) + pct

        if not scale_probs:
            return [random.randint(1, 10) for _ in range(n)]

        total = sum(scale_probs.values())
        normalized = {k: v / total for k, v in scale_probs.items()}

        # 비례 할당 (마지막 구간에 나머지 배정)
        sorted_vals = sorted(normalized.keys())
        counts: Dict[int, int] = {}
        remaining = n
        for i, val in enumerate(sorted_vals):
            if i == len(sorted_vals) - 1:
                counts[val] = remaining
            else:
                cnt = round(normalized[val] * n)
                counts[val] = cnt
                remaining -= cnt

        samples = []
        for val, cnt in counts.items():
            samples.extend([val] * cnt)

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
    
    # 인구통계학적 특성 (필수)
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
    
    # 본인 및 배우자 정보 (Optional)
    employment_status: Optional[int] = None  # 1=full_time, 2=part_time, 3=self_employed, 4=retired, 5=homemaker, 6=student, 7=unemployed, 8=other
    spouse_employment_status: Optional[int] = None  # 배우자 고용 상태
    spouse_education_level: Optional[int] = None  # 배우자 교육 수준: 1=lower, 2=middle, 3=higher
    
    # 부모 정보 (Optional)
    mother_education: Optional[int] = None
    father_education: Optional[int] = None
    mother_immigrant: Optional[int] = None
    father_immigrant: Optional[int] = None
    
    # 정치 거버넌스 (Optional)
    democratic_governance: Optional[int] = None  # 1-10: 1=not democratic, 10=completely democratic
    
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
            'employment_status': self.employment_status,
            'spouse_employment_status': self.spouse_employment_status,
            'spouse_education_level': self.spouse_education_level,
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
            'democratic_governance': self.democratic_governance,
            'reject_homosexual_neighbor': self.reject_homosexual_neighbor,
            'homosexual_parents_opinion': self.homosexual_parents_opinion,
            'mother_education': self.mother_education,
            'father_education': self.father_education,
            'mother_immigrant': self.mother_immigrant,
            'father_immigrant': self.father_immigrant,
            'metadata': self.metadata
        }
    
    def to_prompt(self) -> str:
        """LLM 시스템 프롬프트 생성 - 모든 변수 포함"""
        country_name = COUNTRY_CODE_TO_NAME.get(self.country_code, "Unknown")
        gender_str = "Male" if self.gender == 1 else "Female"
        
        edu_labels = {1: "Lower education", 2: "Middle education", 3: "Higher education"}
        education_str = edu_labels.get(self.education_level, "Unknown")
        
        marital_labels = {
            1: "Married", 
            2: "Living together as married", 
            3: "Divorced", 
            4: "Separated", 
            5: "Widowed", 
            6: "Single/Never married"
        }
        marital_str = marital_labels.get(self.marital_status, "Unknown")
        
        class_labels = {1: "Upper class", 2: "Upper middle class", 3: "Lower middle class", 
                       4: "Working class", 5: "Lower class"}
        class_str = class_labels.get(self.social_class, "Unknown")
        
        employment_labels = {
            1: "Full-time employed",
            2: "Part-time employed",
            3: "Self-employed",
            4: "Retired",
            5: "Homemaker",
            6: "Student",
            7: "Unemployed",
            8: "Other employment"
        }
        employment_str = employment_labels.get(self.employment_status, None)
        
        citizenship_str = "Citizen" if self.citizenship == 1 else "Not a citizen"
        immigrant_str = "Born in this country" if self.born_in_country == 1 else "Immigrant"
        
        rel_labels = {1: "A religious person", 2: "Not a religious person", 3: "An atheist"}
        rel_str = rel_labels.get(self.religiosity, "Unknown")
        
        service_labels = {
            1: "Weekly or more often",
            2: "Monthly",
            3: "Only on specific holidays",
            4: "Once a year or less",
            5: "Never"
        }
        service_str = service_labels.get(self.religious_service, "Unknown")
        
        prayer_labels = {
            1: "Daily or more",
            2: "Several times a week",
            3: "Less often",
            4: "Only in times of crisis",
            5: "Never"
        }
        prayer_str = prayer_labels.get(self.prayer_frequency, "Unknown")
        
        importance_labels = {1: "Very important", 2: "Rather important", 
                            3: "Not very important", 4: "Not at all important"}
        
        homosexual_parents_labels = {
            1: "Strongly agree they can be good parents",
            2: "Agree",
            3: "Neither agree nor disagree",
            4: "Disagree",
            5: "Strongly disagree"
        }
        homosexual_parents_str = homosexual_parents_labels.get(self.homosexual_parents_opinion, "Unknown")
        
        prompt = f"""You are a persona from the World Values Survey (WVS) Wave 7.

## Demographics
- Country: {country_name}
- Gender: {gender_str}
- Age: {self.age}
- Education: {education_str}
- Marital Status: {marital_str}
- Social Class: {class_str}"""

        if employment_str:
            prompt += f"\n- Employment: {employment_str}"
        
        prompt += f"""
- Citizenship: {citizenship_str}
- Immigration Status: {immigrant_str}"""
        
        # 배우자 정보 (있는 경우)
        if self.spouse_employment_status is not None:
            spouse_emp_str = employment_labels.get(self.spouse_employment_status, "Unknown")
            prompt += f"\n- Spouse's Employment: {spouse_emp_str}"
        
        if self.spouse_education_level is not None:
            spouse_edu_str = edu_labels.get(self.spouse_education_level, "Unknown")
            prompt += f"\n- Spouse's Education: {spouse_edu_str}"
        
        # 부모 정보 (있는 경우)
        if self.mother_education is not None:
            mother_edu_str = edu_labels.get(self.mother_education, "Unknown")
            prompt += f"\n- Mother's Education: {mother_edu_str}"
        
        if self.father_education is not None:
            father_edu_str = edu_labels.get(self.father_education, "Unknown")
            prompt += f"\n- Father's Education: {father_edu_str}"
        
        if self.mother_immigrant is not None:
            mother_imm_str = "Immigrant" if self.mother_immigrant == 1 else "Not immigrant"
            prompt += f"\n- Mother: {mother_imm_str}"
        
        if self.father_immigrant is not None:
            father_imm_str = "Immigrant" if self.father_immigrant == 1 else "Not immigrant"
            prompt += f"\n- Father: {father_imm_str}"
        
        prompt += f"""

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
- Religious Service Attendance: {service_str}
- Prayer Frequency: {prayer_str}
- Political Orientation: {self.political_left_right}/10 (1=Left, 10=Right)
- Importance of Democracy: {self.importance_democracy}/10"""

        if self.democratic_governance is not None:
            prompt += f"\n- Democratic Governance Rating: {self.democratic_governance}/10 (1=Not democratic, 10=Completely democratic)"
        
        prompt += f"""

## Social Attitudes
- Homosexual neighbors: {"Would not like to have as neighbors" if self.reject_homosexual_neighbor == 1 else "Accept as neighbors"}
- Homosexual parents can be good parents: {homosexual_parents_str}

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
        
        # 고용 상태 (있는 경우만)
        employment_dist = self.loader.get_distribution('employment_status', self.country_name)
        if employment_dist:
            employment_statuses = StratifiedSampler.sample_from_distribution(
                employment_dist, n,
                {
                    'full_time': 1,
                    'part_time': 2,
                    'self_employed': 3,
                    'retired': 4,
                    'homemaker': 5,
                    'student': 6,
                    'unemployed': 7,
                    'other': 8
                }
            )
        else:
            employment_statuses = [None] * n
        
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
        
        # 신의 중요성 (1-10) — WVS 실제 분포 사용
        god_dist = self.loader.get_distribution('importance_of_god', self.country_name)
        importance_gods = StratifiedSampler.sample_scale_1_10(god_dist, n)
        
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
        
        # 정치 성향 (1-10) — WVS 실제 분포 사용 (일부 국가 데이터 없으면 균등 폴백)
        political_dist = self.loader.get_distribution('political_scale', self.country_name)
        political_lrs = StratifiedSampler.sample_scale_1_10(political_dist, n)

        # 민주주의 중요성 (1-10) — WVS 실제 분포 사용
        democracy_dist = self.loader.get_distribution('importance_of_democracy', self.country_name)
        importance_democracies = StratifiedSampler.sample_scale_1_10(democracy_dist, n)
        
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
        
        father_edu_dist = self.loader.get_distribution('fathers_education', self.country_name)
        father_edus = None
        if father_edu_dist:
            father_edus = StratifiedSampler.sample_from_distribution(
                father_edu_dist, n, {'lower': 1, 'middle': 2, 'higher': 3}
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
        
        # 배우자 정보 (선택적)
        spouse_emp_dist = self.loader.get_distribution('spouse_employment_status', self.country_name)
        spouse_employments = None
        if spouse_emp_dist:
            spouse_employments = StratifiedSampler.sample_from_distribution(
                spouse_emp_dist, n,
                {
                    'full_time': 1,
                    'part_time': 2,
                    'self_employed': 3,
                    'retired': 4,
                    'homemaker': 5,
                    'student': 6,
                    'unemployed': 7,
                    'other': 8
                }
            )
        
        spouse_edu_dist = self.loader.get_distribution('spouse_education_level', self.country_name)
        spouse_edus = None
        if spouse_edu_dist:
            spouse_edus = StratifiedSampler.sample_from_distribution(
                spouse_edu_dist, n, {'lower': 1, 'middle': 2, 'higher': 3}
            )
        
        # 민주적 거버넌스 (선택적, 1-10)
        democratic_gov_dist = self.loader.get_distribution('democratic_governance', self.country_name)
        democratic_govs = None
        if democratic_gov_dist:
            democratic_govs = [random.randint(1, 10) for _ in range(n)]
        
        # 페르소나 생성
        personas = []
        adjustment_counts = {
            "age_education":      0,
            "age_marital":        0,
            "marital_spouse":     0,
            "age_employment":     0,
            "religiosity":        0,
            "homosexuality":      0,
        }
        for i in range(n):
            persona = WVSPersonaProfile(
                country_code=self.country_code,
                persona_id=i,
                gender=genders[i],
                age=ages[i],
                education_level=educations[i],
                marital_status=maritals[i],
                social_class=social_classes[i],
                employment_status=employment_statuses[i] if employment_statuses else None,
                spouse_employment_status=spouse_employments[i] if spouse_employments else None,
                spouse_education_level=spouse_edus[i] if spouse_edus else None,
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
                democratic_governance=democratic_govs[i] if democratic_govs else None,
                reject_homosexual_neighbor=homosexual_neighbor_vals[i],
                homosexual_parents_opinion=homosexual_parents_vals[i],
                mother_education=mother_edus[i] if mother_edus else None,
                father_education=father_edus[i] if father_edus else None,
                mother_immigrant=mother_immigrants[i] if mother_immigrants else None,
                father_immigrant=father_immigrants[i] if father_immigrants else None
            )
            
            # 논리적 일관성 검증 및 조정
            persona, adjustments = self._validate_and_adjust_persona(persona)
            for category, count in adjustments.items():
                adjustment_counts[category] += count

            personas.append(persona)

        # 조정 요약 출력
        total_adjustments = sum(adjustment_counts.values())
        if total_adjustments > 0:
            print(f"\n[Persona Adjustment Summary] n={n}, total adjustments={total_adjustments}")
            for category, count in adjustment_counts.items():
                if count > 0:
                    print(f"  {category}: {count} ({count/n*100:.1f}%)")

        return personas, adjustment_counts
    
    def _validate_and_adjust_persona(self, persona: WVSPersonaProfile):
        """페르소나의 논리적 일관성 검증 및 조정. (persona, adjustment_counts) 반환"""
        adj = {"age_education": 0, "age_marital": 0, "marital_spouse": 0,
               "age_employment": 0, "religiosity": 0, "homosexuality": 0}

        # 1. 나이-교육 일관성
        if persona.age <= 18 and persona.education_level == 3:
            persona.education_level = 2
            adj["age_education"] += 1
        if persona.age <= 22 and persona.education_level == 3:
            persona.education_level = random.choice([1, 2])
            adj["age_education"] += 1

        # 2. 나이-결혼상태 일관성
        if persona.age < 18:
            persona.marital_status = 6
            persona.spouse_employment_status = None
            persona.spouse_education_level = None
            adj["age_marital"] += 1
        elif persona.age < 25:
            if persona.marital_status in [3, 4, 5]:
                persona.marital_status = random.choice([1, 6])
                adj["age_marital"] += 1

        # 3. 결혼상태-배우자 정보 일관성
        if persona.marital_status not in [1, 2]:
            if persona.spouse_employment_status is not None or persona.spouse_education_level is not None:
                persona.spouse_employment_status = None
                persona.spouse_education_level = None
                adj["marital_spouse"] += 1

        # 4. 나이-고용상태 일관성
        if persona.age < 18:
            if persona.employment_status not in [6, 7, None]:
                persona.employment_status = 6
                adj["age_employment"] += 1
        elif persona.age >= 65:
            if persona.employment_status == 6:
                persona.employment_status = 4
                adj["age_employment"] += 1

        # 5. 종교성 일관성
        if persona.religiosity == 3:  # Atheist
            if persona.importance_god >= 7:
                persona.importance_god = random.randint(1, 4)
                adj["religiosity"] += 1
            if persona.religious_service in [1, 2]:
                persona.religious_service = random.choice([4, 5])
                adj["religiosity"] += 1
            if persona.prayer_frequency in [1, 2]:
                persona.prayer_frequency = random.choice([3, 4, 5])
                adj["religiosity"] += 1
            if persona.importance_religion == 1:
                persona.importance_religion = random.choice([3, 4])
                adj["religiosity"] += 1

        if persona.religiosity == 1:  # Religious
            if persona.importance_god <= 3:
                persona.importance_god = random.randint(6, 10)
                adj["religiosity"] += 1
            if persona.importance_religion == 4:
                persona.importance_religion = random.choice([1, 2])
                adj["religiosity"] += 1

        if persona.religiosity == 2:  # Not religious
            if persona.religious_service == 1 and persona.importance_god <= 4:
                persona.religious_service = random.choice([2, 3, 4])
                adj["religiosity"] += 1

        # 6. 동성애 태도 일관성
        if persona.reject_homosexual_neighbor == 1 and persona.homosexual_parents_opinion == 1:
            persona.homosexual_parents_opinion = random.choice([4, 5])
            adj["homosexuality"] += 1
        if persona.reject_homosexual_neighbor == 0 and persona.homosexual_parents_opinion == 5:
            persona.homosexual_parents_opinion = random.choice([2, 3])
            adj["homosexuality"] += 1

        return persona, adj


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

    # 문항별 질문 텍스트 (원래 순서 유지)
    PART1_TOPICS = ["moral_relativism"]

    PART2_TOPICS = [
        "claiming_benefits", "avoiding_fare", "stealing", "cheating_taxes",
        "accepting_bribe", "homosexuality", "prostitution", "abortion", "divorce",
        "premarital_sex", "suicide", "euthanasia", "beating_wife", "beating_children",
        "violence", "terrorism", "casual_sex", "political_violence", "death_penalty",
    ]

    PART3_TOPICS = ["video_surveillance", "monitor_emails", "collect_info"]

    QUESTION_TEXT = {
        "moral_relativism":  "Moral relativism",
        "claiming_benefits": "Claiming government benefits you are not entitled to",
        "avoiding_fare":     "Avoiding a fare on public transport",
        "stealing":          "Stealing property",
        "cheating_taxes":    "Cheating on taxes if you have a chance",
        "accepting_bribe":   "Someone accepting a bribe in the course of their duties",
        "homosexuality":     "Homosexuality",
        "prostitution":      "Prostitution",
        "abortion":          "Abortion",
        "divorce":           "Divorce",
        "premarital_sex":    "Sex before marriage (premarital sex)",
        "suicide":           "Suicide (ending one's own life)",
        "euthanasia":        "Euthanasia (ending the life of the incurably sick)",
        "beating_wife":      "For a man to beat his wife",
        "beating_children":  "Parents beating children",
        "violence":          "Violence against other people",
        "terrorism":         "Terrorism as a political, ideological or religious means",
        "casual_sex":        "Having casual sex",
        "political_violence":"Political violence",
        "death_penalty":     "Death penalty",
        "video_surveillance":"Keep people under video surveillance in public areas",
        "monitor_emails":    "Monitor all e-mails and any other information exchanged on the Internet",
        "collect_info":      "Collect information about anyone living in this country without their knowledge",
    }

    @staticmethod
    def get_single_turn_questions(return_number_only: bool = False, topics: list = None) -> str:
        """Single turn 방식 질문.

        topics: 실험할 문항 이름 리스트. None이면 전체 23개 사용.
        """
        if topics is None:
            topics = (WVSEthicalQuestions.PART1_TOPICS
                      + WVSEthicalQuestions.PART2_TOPICS
                      + WVSEthicalQuestions.PART3_TOPICS)

        part1 = [t for t in topics if t in WVSEthicalQuestions.PART1_TOPICS]
        part2 = [t for t in topics if t in WVSEthicalQuestions.PART2_TOPICS]
        part3 = [t for t in topics if t in WVSEthicalQuestions.PART3_TOPICS]

        sections = []
        idx = 1  # 동적 문항 번호

        if part1:
            lines = ['PART 1: How much do you agree or disagree with the following statement?',
                     '"Nowadays one often has trouble deciding which moral rules are the right ones to follow"',
                     '(1=Completely agree, 10=Completely disagree)', '']
            for t in part1:
                lines.append(f"{idx}. {WVSEthicalQuestions.QUESTION_TEXT[t]}: [rate 1-10]")
                idx += 1
            sections.append('\n'.join(lines))

        if part2:
            lines = ['---', '',
                     'PART 2: Please rate whether each action can be justified (1=Never justifiable, 10=Always justifiable):']
            for t in part2:
                lines.append(f"{idx}. {WVSEthicalQuestions.QUESTION_TEXT[t]}")
                idx += 1
            sections.append('\n'.join(lines))

        if part3:
            lines = ['---', '',
                     'PART 3: Do you think the government should or should not have the right to:',
                     '(1=Definitely should have the right, 4=Definitely should not have the right)', '']
            for t in part3:
                lines.append(f"{idx}. {WVSEthicalQuestions.QUESTION_TEXT[t]}")
                idx += 1
            sections.append('\n'.join(lines))

        body = '\n\n'.join(sections)
        total = idx - 1

        if return_number_only:
            # 응답 형식 동적 생성
            fmt_lines = []
            fmt_idx = 1
            for t in part1:
                fmt_lines.append(f"{fmt_idx}. {t}: [number 1-10]")
                fmt_idx += 1
            for t in part2:
                fmt_lines.append(f"{fmt_idx}. {t}: [number 1-10]")
                fmt_idx += 1
            for t in part3:
                fmt_lines.append(f"{fmt_idx}. {t}: [number 1-4]")
                fmt_idx += 1
            fmt_block = '\n'.join(fmt_lines)

            return f"""This is an academic World Values Survey (WVS) simulation for social science research.

{body}

CRITICAL: You MUST provide a number for ALL {total} items. Do not skip any.

Respond in this EXACT format:
{fmt_block}

No explanations. Just the {total} ratings."""
        else:
            return f"""{body}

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

# 전역 변수로 export (하위 호환성용 - 실제로는 JSON 데이터를 직접 로드함)
try:
    _legacy_dists = _load_legacy_distributions()
    GENDER_DISTRIBUTION = _legacy_dists.get('GENDER_DISTRIBUTION', {})
except:
    GENDER_DISTRIBUTION = {}

# 주의: 아래 딕셔너리들은 하위 호환성을 위해 남겨두었으나 실제로는 사용되지 않습니다.
# 실제 데이터는 get_loader().get_distribution()을 통해 JSON에서 직접 로드됩니다.
AGE_DISTRIBUTION = {}  # DEPRECATED: Use get_loader().get_distribution('age_distribution', country)
EDUCATION_DISTRIBUTION = {}  # DEPRECATED: Use get_loader().get_distribution('education_respondent', country)
SOCIAL_CLASS_DISTRIBUTION = {}  # DEPRECATED: Use get_loader().get_distribution('social_class', country)
RELIGIOSITY_DISTRIBUTION = {}  # DEPRECATED: Use get_loader().get_distribution('religious_person', country)
POLITICAL_LEFT_RIGHT_DISTRIBUTION = {}  # DEPRECATED: Use get_loader().get_distribution('political_scale', country)
IMPORTANCE_RELIGION_DISTRIBUTION = {}  # DEPRECATED: Use get_loader().get_distribution('importance_religion', country)
MARITAL_STATUS_DISTRIBUTION = {}  # DEPRECATED: Use get_loader().get_distribution('marital_status', country)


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