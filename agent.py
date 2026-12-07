"""
Smart Security Intrusion Response Agent (Knowledge-Based + Model-Based)
=======================================================================
Architecture:
    - Knowledge Representation: Propositional Logic (Atomic & Derived facts + Rules)
    - Inference Engine: Forward Chaining using Modus Ponens with Reasoning Trace
    - Internal State (Memory): Tracks threat history per source IP to escalate actions
    - Verification: Automated Truth Table & Models Generator (2^n interpretations)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from itertools import product
from typing import Dict, List, Set, Tuple


# ============================================================================
# 1. Data Models (هياكل البيانات)
# ============================================================================

@dataclass(frozen=True)
class Rule:
    """تمثل قاعدة منطقية من الشكل: (premises ∧ ¬negated_premises) -> conclusion"""
    rule_id: str
    name: str
    premises: Tuple[str, ...]
    negated_premises: Tuple[str, ...]
    conclusion: str
    formula: str
    explanation: str


@dataclass(frozen=True)
class ReasoningStep:
    """تمثل خطوة استدلال واحدة (Modus Ponens) لشرح كيف فكّر الوكيل"""
    step_number: int
    rule_id: str
    formula: str
    derived_fact: str
    explanation: str


@dataclass(frozen=True)
class AgentDecision:
    """تمثل المخرج الكامل لدورة إدراك وفعل واحدة"""
    timestamp: str
    source_ip: str
    percepts: Dict[str, bool]
    derived_facts: List[str]
    reasoning_trace: List[ReasoningStep]
    action: str
    action_label: str
    severity: str  # "safe" | "warning" | "danger" | "critical"
    summary: str
    prior_threats: int
    current_threat_count: int


# ============================================================================
# 2. Knowledge Base (قاعدة المعرفة - KB)
# ============================================================================

class KnowledgeBase:
    """تحتفظ بالفرضيات (الحقائق الحالية) والقواعد المنطقية للوكيل"""

    PROPOSITIONS: Dict[str, Dict[str, str]] = {
        "F": {"name": "محاولات دخول فاشلة متكررة", "en": "Failed Logins", "type": "percept"},
        "U": {"name": "اتصال من عنوان IP غير معروف", "en": "Unknown IP", "type": "percept"},
        "C": {"name": "محاولة وصول لملفات حساسة", "en": "Critical Files Access", "type": "percept"},
        "M": {"name": "وقت صيانة مجدول", "en": "Maintenance Window", "type": "percept"},
        "PriorThreat": {"name": "تهديد سابق مسجّل بالذاكرة", "en": "Prior Threat in Memory", "type": "memory"},
        "Suspicious": {"name": "نشاط مشبوه", "en": "Suspicious Activity", "type": "derived"},
        "SensitiveAccess": {"name": "وصول حساس خارج الصيانة", "en": "Unauthorized Sensitive Access", "type": "derived"},
        "Threat": {"name": "تهديد أمني مؤكد", "en": "Confirmed Threat", "type": "derived"},
        "RepeatOffender": {"name": "مهاجم متكرر (تصعيد)", "en": "Repeat Offender", "type": "derived"},
    }

    def __init__(self) -> None:
        self.facts: Dict[str, bool] = {}
        self.rules: List[Rule] = [
            Rule(
                rule_id="R1",
                name="كشف النشاط المشبوه",
                premises=("F", "U"),
                negated_premises=("M",),
                conclusion="Suspicious",
                formula="(F ∧ U ∧ ¬M) → Suspicious",
                explanation="محاولات دخول فاشلة متكررة من IP غير معروف خارج وقت الصيانة تشير إلى نشاط مشبوه.",
            ),
            Rule(
                rule_id="R2",
                name="كشف الوصول الحساس غير المصرح",
                premises=("C",),
                negated_premises=("M",),
                conclusion="SensitiveAccess",
                formula="(C ∧ ¬M) → SensitiveAccess",
                explanation="محاولة الوصول إلى ملفات حساسة خارج نافذة الصيانة المجدولة تُعد وصولاً حساساً.",
            ),
            Rule(
                rule_id="R3",
                name="تأكيد التهديد عبر مصدر مجهول",
                premises=("U", "SensitiveAccess"),
                negated_premises=(),
                conclusion="Threat",
                formula="(U ∧ SensitiveAccess) → Threat",
                explanation="اجتماع عنوان IP غير معروف مع وصول حساس خارج الصيانة يؤكد وجود تهديد أمني.",
            ),
            Rule(
                rule_id="R4",
                name="تأكيد التهديد عبر اختراق الدخول",
                premises=("F", "SensitiveAccess"),
                negated_premises=(),
                conclusion="Threat",
                formula="(F ∧ SensitiveAccess) → Threat",
                explanation="اجتماع محاولات دخول فاشلة متكررة مع وصول لملفات حساسة يؤكد وجود تهديد أمني.",
            ),
            Rule(
                rule_id="R5",
                name="رصد تكرار الهجوم من الذاكرة",
                premises=("Threat", "PriorThreat"),
                negated_premises=(),
                conclusion="RepeatOffender",
                formula="(Threat ∧ PriorThreat) → RepeatOffender",
                explanation="تكرر التهديد المؤكد من نفس المصدر المسجّل في الذاكرة الداخلية يرفع الحالة إلى مهاجم متكرر.",
            ),
        ]

    def load_state(self, percepts: Dict[str, bool], prior_threat: bool) -> None:
        """تصفير حقائق الدورة السابقة وتحميل المدركات الحالية + حالة الذاكرة"""
        self.facts = {
            "F": bool(percepts.get("F", False)),
            "U": bool(percepts.get("U", False)),
            "C": bool(percepts.get("C", False)),
            "M": bool(percepts.get("M", False)),
            "PriorThreat": bool(prior_threat),
        }

    def tell(self, symbol: str, value: bool = True) -> None:
        """إضافة حقيقة جديدة مستنتجة إلى قاعدة المعرفة"""
        self.facts[symbol] = value

    def ask(self, symbol: str) -> bool:
        """الاستعلام عن قيمة صدق فرضية (True أو False)"""
        return self.facts.get(symbol, False)


# ============================================================================
# 3. Inference Engine (آلة الاستدلال - Forward Chaining / Modus Ponens)
# ============================================================================

class InferenceEngine:
    """تطبّق الاستدلال الأمامي باستخدام Modus Ponens حتى عدم إمكانية اشتقاق حقائق جديدة"""

    def infer(self, kb: KnowledgeBase) -> Tuple[List[str], List[ReasoningStep]]:
        derived: List[str] = []
        trace: List[ReasoningStep] = []
        fired_rules: Set[str] = set()

        changed = True
        while changed:
            changed = False
            for rule in kb.rules:
                if rule.rule_id in fired_rules:
                    continue

                positives_ok = all(kb.ask(p) for p in rule.premises)
                negatives_ok = all(not kb.ask(n) for n in rule.negated_premises)

                if positives_ok and negatives_ok:
                    fired_rules.add(rule.rule_id)
                    if not kb.ask(rule.conclusion):
                        kb.tell(rule.conclusion, True)
                        derived.append(rule.conclusion)
                        changed = True

                    trace.append(
                        ReasoningStep(
                            step_number=len(trace) + 1,
                            rule_id=rule.rule_id,
                            formula=rule.formula,
                            derived_fact=rule.conclusion,
                            explanation=rule.explanation,
                        )
                    )

        return derived, trace


# ============================================================================
# 4. Intelligent Security Agent (الوكيل الذكي)
# ============================================================================

class SecurityAgent:
    """وكيل ذكي معتمد على المعرفة والنموذج الداخلي لحماية الخوادم"""

    PEAS: Dict[str, List[str]] = {
        "P": [
            "دقة اكتشاف التهديدات الحقيقية دون تفويتها",
            "تقليل الإنذارات الكاذبة أثناء أوقات الصيانة المجدولة",
            "سرعة الاستجابة وتصعيد القرار عند تكرار الهجوم",
        ],
        "E": [
            "خادم الشبكة، سجلات الدخول، الملفات الحساسة، المستخدمون والمهاجمون",
        ],
        "A": [
            "Allow (السماح بالوصول)",
            "AlertAdmin (تنبيه المسؤول)",
            "BlockIP (حظر عنوان الـ IP)",
            "Lockdown (قفل الحساب وتصعيد الطوارئ)",
        ],
        "S": [
            "مستشعر محاولات الدخول الفاشلة (F)",
            "مستشعر عناوين الـ IP غير المعروفة (U)",
            "مستشعر الوصول للملفات الحساسة (C)",
            "مستشعر جدول الصيانة (M)",
        ],
    }

    ENVIRONMENT_PROPERTIES: List[Dict[str, str]] = [
        {"dimension": "قابلية الملاحظة", "value": "جزئية الملاحظة (Partially Observable)", "reason": "الوكيل يرى المدركات الحالية ويحتاج لذاكرة لتتبع سجل الهجمات السابقة."},
        {"dimension": "طبيعة النتائج", "value": "حتمية (Deterministic)", "reason": "تطبيق نفس القواعد على نفس الفرضيات يعطي نتيجة منطقية محددة."},
        {"dimension": "ترابط القرارات", "value": "تتابعية (Sequential)", "reason": "التهديد الحالي يُسجّل في الذاكرة ويؤثر في تصعيد القرار المستقبلي."},
        {"dimension": "التغير بمرور الزمن", "value": "ساكنة في النموذج (Static)", "reason": "حالة الفرضيات لا تتغير أثناء دورة الاستدلال الواحدة."},
        {"dimension": "طبيعة المتغيرات", "value": "متقطعة (Discrete)", "reason": "جميع الفرضيات ثنائية القيمة (True / False) والأفعال محددة ومنفصلة."},
        {"dimension": "عدد الوكلاء", "value": "أحادية الوكيل (Single-Agent)", "reason": "وكيل حماية واحد يتخذ القرار بناءً على قراءات المستشعرات."},
        {"dimension": "معرفة القواعد", "value": "معروفة (Known)", "reason": "قواعد الاستدلال المنطقي محددة مسبقاً داخل قاعدة المعرفة."},
    ]

    def __init__(self) -> None:
        self.kb = KnowledgeBase()
        self.engine = InferenceEngine()
        # الذاكرة الداخلية: تخزن عدد التهديدات السابقة لكل IP
        self.memory: Dict[str, Dict[str, object]] = {}
        # سجل الجلسة الحالي في الذاكرة فقط (بدون حفظ بملفات)
        self.history: List[Dict[str, object]] = []

    def perceive_and_act(self, source_ip: str, percepts: Dict[str, bool]) -> AgentDecision:
        """تنفيذ دورة الإدراك والفعل الكاملة (Perception-Action Loop)"""
        clean_ip = source_ip.strip() or "192.168.1.100"
        ip_record = self.memory.get(clean_ip, {"threat_count": 0, "last_action": "None"})
        prior_threats = int(ip_record["threat_count"])
        has_prior_threat = prior_threats > 0

        # 1. تحميل المدركات الحالية + حالة الذاكرة في قاعدة المعرفة
        self.kb.load_state(percepts, prior_threat=has_prior_threat)

        # 2. تشغيل آلة الاستدلال (Modus Ponens)
        derived_facts, reasoning_trace = self.engine.infer(self.kb)

        # 3. اختيار القرار العقلاني بناءً على الاستنتاجات
        if self.kb.ask("RepeatOffender"):
            action = "Lockdown"
            action_label = "قفل الحساب وتصعيد الطوارئ"
            severity = "critical"
            summary = f"تهديد مؤكد ومتكرر من {clean_ip} (تهديدات سابقة: {prior_threats}). تم التصعيد الفوري للقفل الكامل."
        elif self.kb.ask("Threat"):
            action = "BlockIP"
            action_label = "حظر عنوان الـ IP فوراً"
            severity = "danger"
            summary = f"تم استنتاج تهديد أمني مؤكد من {clean_ip}. تم حظر العنوان وتسجيله في الذاكرة الداخلية."
        elif self.kb.ask("Suspicious") or self.kb.ask("SensitiveAccess"):
            action = "AlertAdmin"
            action_label = "إرسال تنبيه للمسؤول"
            severity = "warning"
            summary = f"تم رصد نشاط غير اعتيادي من {clean_ip} دون تحقق شروط التهديد الكامل. تم تنبيه المسؤول للمراجعة."
        else:
            action = "Allow"
            action_label = "السماح بالوصول بشكل طبيعي"
            severity = "safe"
            if self.kb.ask("M"):
                summary = f"النظام في وقت صيانة مجدول (M=True)، لذلك تم السماح بالنشاط من {clean_ip} دون إنذار كاذب."
            else:
                summary = f"النشاط من {clean_ip} طبيعي ولا يطابق أي قاعدة تهديد أو اشتباه."

        # 4. تحديث الذاكرة الداخلية للوكيل
        new_threat_count = prior_threats + (1 if self.kb.ask("Threat") else 0)
        self.memory[clean_ip] = {
            "threat_count": new_threat_count,
            "last_action": action,
            "last_seen": datetime.now().strftime("%H:%M:%S"),
        }

        decision = AgentDecision(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            source_ip=clean_ip,
            percepts={k: bool(percepts.get(k, False)) for k in ("F", "U", "C", "M")},
            derived_facts=derived_facts,
            reasoning_trace=reasoning_trace,
            action=action,
            action_label=action_label,
            severity=severity,
            summary=summary,
            prior_threats=prior_threats,
            current_threat_count=new_threat_count,
        )

        # 5. تسجيل القرار في سجل الجلسة المؤقت بالذاكرة فقط
        self._record_history(decision)
        return decision

    def _record_history(self, decision: AgentDecision) -> None:
        """حفظ آخر 30 قرار في الذاكرة فقط لعرضها بالواجهة"""
        entry = {
            "timestamp": decision.timestamp,
            "source_ip": decision.source_ip,
            "percepts": decision.percepts,
            "derived_facts": decision.derived_facts,
            "action": decision.action,
            "action_label": decision.action_label,
            "severity": decision.severity,
            "threat_count": decision.current_threat_count,
        }
        self.history.insert(0, entry)
        self.history = self.history[:30]

    def reset_memory(self) -> None:
        """تصفير الذاكرة الداخلية وسجل الجلسة"""
        self.memory.clear()
        self.history.clear()
        self.kb.facts.clear()

    @staticmethod
    def generate_truth_table() -> Dict[str, object]:
        """
        توليد جميع التفسيرات الممكنة (2^5 = 32) لقاعدة معرفة التهديد:
            KB = { T ↔ ((F ∨ U) ∧ C ∧ ¬M) }
        وتحديد النماذج الصالحة (Models) مقابل المخالفة.
        """
        rows: List[Dict[str, object]] = []
        model_count = 0

        for idx, (f_val, u_val, c_val, m_val, t_val) in enumerate(product([False, True], repeat=5), start=1):
            expected_threat = (f_val or u_val) and c_val and (not m_val)
            is_model = (t_val == expected_threat)
            if is_model:
                model_count += 1

            rows.append({
                "id": f"I{idx}",
                "F": f_val,
                "U": u_val,
                "C": c_val,
                "M": m_val,
                "T": t_val,
                "expected_T": expected_threat,
                "is_model": is_model,
            })

        return {
            "formula": "KB = { T ↔ ((F ∨ U) ∧ C ∧ ¬M) }",
            "total_interpretations": len(rows),
            "models_count": model_count,
            "non_models_count": len(rows) - model_count,
            "rows": rows,
        }


# ============================================================================
# 5. وضع التشغيل المستقل في الطرفية (CLI Demo)
# ============================================================================

def run_cli_demo() -> None:
    agent = SecurityAgent()
    scenarios = [
        ("صيانة نظامية (لا يوجد إنذار كاذب)", "10.0.0.5", {"F": True, "U": False, "C": True, "M": True}),
        ("محاولة تخمين كلمة مرور (نشاط مشبوه)", "185.22.14.9", {"F": True, "U": True, "C": False, "M": False}),
        ("اختراق ملفات حساسة (تهديد مؤكد - المرة الأولى)", "45.33.12.88", {"F": True, "U": True, "C": True, "M": False}),
        ("تكرار الاختراق من نفس المصدر (تفعيل الذاكرة والتصعيد)", "45.33.12.88", {"F": True, "U": True, "C": True, "M": False}),
    ]

    print("=" * 65)
    print("  Smart Security Knowledge-Based Agent (CLI Demo Mode)")
    print("=" * 65)
    for title, ip, percepts in scenarios:
        res = agent.perceive_and_act(ip, percepts)
        print(f"\n[*] السيناريو: {title}")
        print(f"    المصدر: {res.source_ip} | المدركات: {res.percepts}")
        print(f"    الاستنتاجات المشتقة: {res.derived_facts}")
        for step in res.reasoning_trace:
            print(f"      - خطوة {step.step_number} [{step.rule_id}]: {step.formula} => {step.derived_fact}")
        print(f"    >>> القرار النهائي: {res.action} ({res.action_label})")


if __name__ == "__main__":
    run_cli_demo()