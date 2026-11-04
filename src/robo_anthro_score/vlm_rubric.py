"""Provisional, criterion-specific 0–7 anchors for the 18 questionnaire criteria.

The source questionnaire did not establish approved numeric 0–7 anchors for all
criteria. ``draft-1`` makes the visible endpoints and ordinal intermediate levels
explicit, but is not expert-validated. Keep results provisional until the
original scale and photo mapping are independently confirmed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final

LEGACY_RUBRIC_VERSION: Final = "draft-0"
RUBRIC_VERSION: Final = "draft-1"
RUBRIC_STATUS: Final = "provisional"


@dataclass(frozen=True, slots=True)
class Criterion:
    code: str
    feature_name: str
    label_ru: str
    anchor_zero_ru: str
    anchor_seven_ru: str
    note_ru: str = ""


CRITERIA: Final[tuple[Criterion, ...]] = (
    Criterion("P01", "body_proportions", "Общие пропорции тела",
              "Пропорции или силуэт явно не соответствуют человеческой анатомии",
              "Плечи, торс и таз близки к человеческим пропорциям"),
    Criterion("P02", "posture", "Естественность позы",
              "Поза явно ригидная или механически неестественная",
              "Положение тела и видимые изгибы спины или шеи естественно человекоподобны"),
    Criterion("P03", "limbs", "Строение конечностей и кистей",
              "Конечности или кисти выглядят механическими; сочленения либо провода открыты",
              "Конечности человекоподобны; видны пять пальцев, сочленения скрыты"),
    Criterion("P04", "body_covering", "Покрытие тела",
              "Заметны технологические панели, швы, болты или кабели; нет покрытия, похожего на кожу",
              "Покрытие имитирует кожу, технологические детали почти не видны"),
    Criterion("P05", "clothing", "Одежда, скрывающая механизмы",
              "Одежды нет либо она не скрывает несущие механизмы",
              "Одежда явно скрывает несущие механизмы"),
    Criterion("F01", "skull_architecture", "Объём и архитектура черепа/лица",
              "Плоский дисплей или лицо без объёмного рельефа",
              "Выражен объём черт лица: щёк, челюсти и переносицы"),
    Criterion("F02", "eyes_gaze", "Глаза и взгляд",
              "Нет читаемой структуры глаз либо заметен эффект пустого стекла",
              "Видны склера, радужка, зрачок и глубина взгляда"),
    Criterion("F03", "facial_expression", "Выражение лица",
              "Маска или неподвижное лицо без видимых мимических деталей",
              "Явно видны губы, складки и другие детали мимического рельефа"),
    Criterion("F04", "skin_texture", "Текстура кожи",
              "Однородная синтетическая или глянцевая поверхность",
              "Матовая фактура, похожая на кожу, с видимыми порами или полутонами"),
    Criterion("F05", "hair", "Волосы, брови и ресницы",
              "Естественная фактура волос, бровей и ресниц отсутствует или выглядит формованной",
              "Фактура волос, бровей и ресниц выглядит естественной"),
    Criterion("D01", "gender_presentation", "Гендерная презентация в дизайне",
              "Гендерная презентация в дизайне не выражена",
              "Гендерная презентация в стилизованных чертах выражена сильно",
              "Оценивайте только видимые стилистические решения робота, не личность человека."),
    Criterion("D02", "ethnic_definition", "Этническая определённость стилизованного дизайна",
              "В дизайне не читаются отдельные стилизованные человекоподобные фенотипические признаки",
              "Такие признаки в дизайне явно стилизованы",
              "Методологически слабый критерий: не называйте и не выводите реальную расовую или этническую группу."),
    Criterion("D03", "age_presentation", "Возрастная презентация в дизайне",
              "Возрастная презентация в дизайне неразличима",
              "Ясно читается стилизованный возрастной этап: детский, юный или зрелый",
              "Оценивайте только стилизацию робота, не выводите реальный возраст человека."),
    Criterion("E01", "impression_attractiveness", "Привлекательность/гармоничность",
              "Отталкивающий или дефектный по субъективному впечатлению анкеты",
              "Привлекательный или гармоничный",
              "Субъективное впечатление от изображения, не объективное свойство или реакция конкретного зрителя."),
    Criterion("E02", "impression_openness", "Открытость/дистанция",
              "Враждебный или дистанцирующий",
              "Располагающий или открытый к диалогу",
              "Оценивайте только впечатление от видимого дизайна, не намерения или поведение робота."),
    Criterion("E03", "impression_warmth", "Теплота",
              "Холодный или машинный",
              "Тёплый, отзывчивый или живой",
              "Оценивайте впечатление от изображения, не реальное эмоциональное состояние или отклик."),
    Criterion("E04", "impression_competence", "Компетентность",
              "Игрушечный или несерьёзный",
              "Надёжный или компетентный",
              "Это впечатление от внешнего вида, не утверждение о реальных возможностях робота."),
    Criterion("E05", "impression_safety", "Безопасность",
              "Тревожный или зловещий",
              "Психологически комфортный или безопасный",
              "Это субъективное впечатление от изображения, не оценка фактической безопасности."),
)

CRITERION_CODES: Final[tuple[str, ...]] = tuple(item.code for item in CRITERIA)
FEATURE_NAMES: Final[tuple[str, ...]] = tuple(item.feature_name for item in CRITERIA)
CRITERIA_BY_CODE: Final[dict[str, Criterion]] = {item.code: item for item in CRITERIA}

# Six intermediate categories per criterion; each is a provisional ordinal
# description, not an equal-interval interpolation between endpoints.
_INTERMEDIATE_RU: Final[dict[str, tuple[str, ...]]] = {
    "P01": (
        "Силуэт не имеет человекоподобной компоновки; видны отдельные модули.",
        "Есть корпус, но не читается человекоподобная связка плеч, торса и таза.",
        "Части тела узнаваемы, но несколько основных пропорций резко отличаются от человеческих.",
        "Торс человекоподобен, однако заметно нарушены пропорции плеч, корпуса или таза.",
        "Пропорции в целом человекоподобны, но видны выраженные локальные отклонения.",
        "Пропорции почти человеческие; заметны лишь небольшие отклонения.",
    ),
    "P02": (
        "Положение явно механическое или не образует читаемой человеческой позы.",
        "Поза крайне скованная; видны резкие механические углы или неестественная ось корпуса.",
        "Человеческая поза распознаётся, но несколько изгибов или положений суставов неестественны.",
        "Поза в целом человекоподобна, но заметно статична или скована в отдельных областях.",
        "Большинство видимых изгибов выглядят естественно; остаются заметные искусственные линии.",
        "Поза почти естественна; виден только один небольшой признак скованности.",
    ),
    "P03": (
        "Человекоподобных конечностей или кистей нет либо видны только отдельные механические звенья.",
        "Конечности явно механические, с крупными открытыми приводами или простыми захватами.",
        "Форма конечностей частично человекоподобна, но кисти или сочленения заметно механические.",
        "Конечности в основном человекоподобны; пальцы упрощены или механические узлы открыты.",
        "Руки и кисти выглядят близкими к человеческим, но видны существенные механические отличия.",
        "Конечности и кисти почти человекоподобны; заметны небольшие отличия числа/формы пальцев или шарниров.",
    ),
    "P04": (
        "Поверхность преимущественно открытая и техногенная, без покрытия, похожего на кожу.",
        "Крупные гладкие панели закрывают корпус, но материал явно пластик или металл.",
        "Покрытие смешанное: часть корпуса закрыта, многие швы или технические элементы заметны.",
        "Большая часть корпуса закрыта; поверхность местами напоминает кожу, но выглядит синтетической.",
        "Кожеподобное покрытие заметно на основных областях, однако искусственный материал очевиден.",
        "Покрытие близко к кожеподобному; остаются видимые швы, блеск или отдельные технические детали.",
    ),
    "P05": (
        "Одежды нет либо на видимой конструкции нет одежды, закрывающей механизмы.",
        "Есть декоративный элемент одежды, но несущие механизмы остаются открытыми.",
        "Одежда закрывает отдельные участки, но большая часть механизмов хорошо видна.",
        "Одежда закрывает некоторые несущие детали, однако механизмы заметны в нескольких областях.",
        "Одежда скрывает большинство механизмов, но отдельные конструктивные элементы явно открыты.",
        "Одежда почти полностью скрывает несущие механизмы; видны лишь небольшие технические детали.",
    ),
    "F01": (
        "Лицо отсутствует или представлено плоской поверхностью без читаемого рельефа.",
        "Есть плоский дисплей или передняя панель с минимальным намёком на лицо.",
        "Лицо распознаётся, но объём очень упрощён; переносица, щёки или челюсть почти не выделены.",
        "Несколько черт имеют объём, но архитектура лица явно схематична или угловата.",
        "Объём лица читается; основные пропорции заметно стилизованы или упрощены.",
        "Черты близки к человеческой архитектуре; небольшие отличия объёма остаются заметны.",
    ),
    "F02": (
        "Глаза не видны или представлены простыми индикаторами без структуры глаза.",
        "Глазоподобные элементы видны, но похожи на плоские точки, линзы или пиксели.",
        "Глаза различимы, однако радужка, зрачок или склера упрощены либо слабо разделены.",
        "Радужка и зрачок читаются, но глубина или форма глаза заметно искусственны.",
        "Склера, радужка и зрачок различимы; глубина взгляда ограничена или стеклянная.",
        "Структура глаз и глубина выглядят реалистично; остаётся небольшая синтетическая заметность.",
    ),
    "F03": (
        "Лицо — маска или экран; видимые детали не создают мимического рельефа.",
        "Есть простые черты лица, но губы и складки отсутствуют или выглядят нарисованными.",
        "Рельеф отдельных черт виден, однако выражение остаётся сильно маскообразным.",
        "Губы или складки различимы, но мимический рельеф слабый или геометрически упрощённый.",
        "Несколько деталей рельефа хорошо видны; выражение остаётся заметно искусственным.",
        "Губы и складки выглядят правдоподобно; небольшая искусственность рельефа сохраняется.",
    ),
    "F04": (
        "Видимая поверхность явно однородная, глянцевая или синтетическая.",
        "Поверхность преимущественно гладкая; фактура и тон почти не меняются.",
        "Есть небольшая матовость или вариация тона, но фактура остаётся явно искусственной.",
        "Некоторые участки напоминают кожу, хотя общий блеск или равномерность выдают материал.",
        "Фактура заметно кожеподобна; поры или полутона ограничены и материал ещё различим.",
        "Поры или полутона видны и поверхность матовая; синтетичность проявляется лишь слабо.",
    ),
    "F05": (
        "Волосы, брови и ресницы отсутствуют либо явно формованы без волокнистой фактуры.",
        "Волосоподобные элементы минимальны; видны гладкие или литые формы.",
        "Причёска или брови распознаются, но выглядят однородной формой или условным рисунком.",
        "Волосы выглядят как отдельный искусственный материал; отдельные волокна почти неразличимы.",
        "Видна волокнистая фактура, но укладка или брови заметно напоминают парик/форму.",
        "Фактура волос и бровей правдоподобна; небольшая искусственность отдельных деталей остаётся.",
    ),
    "D01": (
        "В видимой стилизации нет читаемых гендерно-кодированных дизайнерских признаков.",
        "Присутствует один слабый стилистический сигнал, сам по себе неоднозначный.",
        "Несколько слабых сигналов дают лишь неопределённую гендерно-кодированную стилизацию.",
        "Стилизация заметна, но сочетает или ослабляет признаки так, что направление неясно.",
        "Дизайн последовательно использует некоторые гендерно-кодированные стилистические признаки.",
        "Стилизация выражена сильно и последовательно, с небольшими неоднозначными деталями.",
    ),
    "D02": (
        "В стилизованном дизайне не читаются отдельные человекоподобные фенотипические акценты.",
        "Есть один слабый и неспецифичный стилистический акцент.",
        "Несколько неоднозначных акцентов заметны, но не образуют чёткой стилизации.",
        "Некоторые черты последовательно стилизованы, однако общий рисунок остаётся смешанным.",
        "Стилизация заметна в нескольких чертах, без однозначной визуальной системы.",
        "Стилизованные человекоподобные черты выражены согласованно; трактовка всё ещё условна.",
    ),
    "D03": (
        "В видимом дизайне нет читаемых стилизованных возрастных сигналов.",
        "Присутствует один слабый возрастной стилистический сигнал.",
        "Несколько слабых сигналов позволяют предположить стилизацию, но она неоднозначна.",
        "Возрастная стилизация заметна, но её направление или выраженность неясны.",
        "Дизайн последовательно передаёт один стилизованный возрастной этап.",
        "Возрастная стилизация ясна и выражена; остаются отдельные неоднозначные детали.",
    ),
    "E01": (
        "Впечатление резко дисгармоничное или отталкивающее по видимому дизайну.",
        "Заметны несколько сильных визуальных несоответствий; впечатление преимущественно негативное.",
        "Есть выраженные дисгармоничные черты, несмотря на отдельные удачные решения.",
        "Впечатление смешанное: гармоничные и дисгармоничные решения сопоставимы.",
        "В целом гармоничный дизайн с несколькими заметными шероховатостями.",
        "Дизайн выглядит убедительно гармоничным; остаются лишь небольшие визуальные огрехи.",
    ),
    "E02": (
        "Видимый дизайн создаёт сильное впечатление враждебности или дистанции.",
        "Несколько заметных сигналов воспринимаются как закрытые или отстранённые.",
        "Образ скорее дистанцирующий, хотя отдельные элементы выглядят нейтрально.",
        "Впечатление смешанное или нейтральное; сигналы открытости и дистанции уравновешены.",
        "Образ скорее располагающий, с отдельными сдержанными элементами.",
        "Большинство видимых сигналов воспринимается как открытое и располагающее.",
    ),
    "E03": (
        "Видимый дизайн создаёт резко холодное, механическое впечатление.",
        "Преобладают холодные или безличные визуальные сигналы.",
        "Образ в основном машинный, хотя отдельные детали смягчают впечатление.",
        "Впечатление смешанное: холодные и тёплые стилистические сигналы сопоставимы.",
        "Образ скорее тёплый и живой, но остаются заметные машинные признаки.",
        "Большинство деталей создаёт тёплое, отзывчивое впечатление; синтетичность слабо заметна.",
    ),
    "E04": (
        "Видимый дизайн резко игрушечный или несерьёзный.",
        "Образ сильно упрощён или декоративен и мало похож на профессиональную систему.",
        "Преобладают несерьёзные визуальные сигналы, хотя конструкция выглядит функциональной.",
        "Впечатление смешанное: есть признаки надёжности и несерьёзные дизайнерские решения.",
        "Внешний вид скорее компетентный, но отдельные детали снижают убедительность.",
        "Дизайн выглядит профессиональным и надёжным; остаются небольшие несерьёзные элементы.",
    ),
    "E05": (
        "Видимый дизайн создаёт резко тревожное или зловещее впечатление.",
        "Несколько сильных визуальных сигналов воспринимаются как тревожные.",
        "Образ скорее вызывает настороженность, хотя отдельные элементы нейтральны.",
        "Впечатление смешанное или нейтральное; тревожные и успокаивающие сигналы сопоставимы.",
        "Образ скорее комфортный и безопасный по внешнему виду, с отдельными настораживающими деталями.",
        "Большинство деталей выглядит успокаивающе; тревожное впечатление минимально.",
    ),
}

_ENGLISH_ANCHORS: Final[dict[str, tuple[str, str, str, str]]] = {
    "P01": ("Overall body proportions", "The silhouette or proportions are clearly unlike human anatomy",
            "Shoulders, torso, and pelvis closely follow human proportions", ""),
    "P02": ("Naturalness of posture", "The posture is rigid or mechanically unnatural",
            "Body position and visible back or neck curves look naturally human-like", ""),
    "P03": ("Limb and hand construction", "Limbs or hands look mechanical; joints or cables are exposed",
            "Limbs are human-like; five fingers are visible and joints are concealed", ""),
    "P04": ("Body covering", "Technological panels, seams, bolts, or cables are prominent; there is no skin-like covering",
            "The covering looks skin-like and technological details are barely visible", ""),
    "P05": ("Clothing that conceals mechanisms", "There is no clothing, or clothing does not hide structural mechanisms",
            "Clothing clearly conceals structural mechanisms", ""),
    "F01": ("Skull and face architecture", "A flat display or face has no three-dimensional relief",
            "Facial volume is pronounced in the cheeks, jaw, and nasal bridge", ""),
    "F02": ("Eyes and gaze", "Eye structure is not readable or the eyes look like empty glass",
            "Sclera, iris, pupils, and eye depth are visible", ""),
    "F03": ("Facial expression", "A mask-like or static face has no visible expression details",
            "Lips, folds, and other facial-expression relief details are clearly visible", ""),
    "F04": ("Skin texture", "The surface is uniformly synthetic or glossy",
            "A matte skin-like texture has visible pores or tonal variation", ""),
    "F05": ("Hair, eyebrows, and eyelashes", "Natural hair, eyebrow, and eyelash texture is absent or molded-looking",
            "Hair, eyebrow, and eyelash texture looks natural", ""),
    "D01": ("Gender presentation in the design", "Gender presentation is not expressed in the design",
            "Gender presentation is strongly expressed in stylized features",
            "Assess visible robot styling only, never a person's gender identity."),
    "D02": ("Ethnic definition in stylized design", "Distinct stylized human-associated phenotype cues are not readable in the design",
            "Such cues are clearly stylized in the design",
            "Methodologically weak: never name or infer a real-world racial or ethnic group."),
    "D03": ("Age presentation in the design", "Age presentation is indeterminate in the design",
            "A stylized age stage is clear: childlike, youthful, or mature",
            "Assess robot styling only; never infer a real person's age."),
    "E01": ("Attractiveness and harmony", "Repulsive or defective, according to the questionnaire's subjective impression",
            "Attractive or harmonious", "Subjective impression from the image, not an objective trait or any viewer's actual reaction."),
    "E02": ("Openness and distance", "Hostile or distant", "Welcoming or open to dialogue",
            "Assess only the visible design impression, not the robot's intentions or behavior."),
    "E03": ("Warmth", "Cold or machine-like", "Warm, responsive, or lively",
            "Assess the image impression, not a real emotional state or response."),
    "E04": ("Competence", "Toy-like or unserious", "Reliable or competent",
            "This is an appearance impression, not a claim about actual robot capabilities."),
    "E05": ("Safety", "Unsettling or ominous", "Psychologically comfortable or safe",
            "This is a subjective image impression, not an assessment of actual safety."),
}

_INTERMEDIATE_EN: Final[dict[str, tuple[str, ...]]] = {
    "P01": (
        "The silhouette has no human-like arrangement; only separate modules are apparent.",
        "A body is present, but shoulders, torso, and pelvis do not read as a human-like unit.",
        "Body parts are recognizable, but several major proportions differ sharply from human anatomy.",
        "The torso is human-like, while shoulder, body, or pelvis proportions remain noticeably unlike a person.",
        "Proportions are broadly human-like, with clear local deviations.",
        "Proportions are nearly human; only small deviations are apparent.",
    ),
    "P02": (
        "The visible configuration is clearly mechanical or does not form a readable human pose.",
        "The pose is very stiff, with sharp mechanical angles or an unnatural body axis.",
        "A human pose is recognizable, but several visible curves or joint positions look unnatural.",
        "The pose is broadly human-like, but visibly static or stiff in some areas.",
        "Most visible curves look natural, although artificial lines remain noticeable.",
        "The pose looks almost natural, with only one small sign of stiffness.",
    ),
    "P03": (
        "Human-like limbs or hands are absent, or only separate mechanical links are visible.",
        "Limbs are clearly mechanical, with large exposed actuators or simple grippers.",
        "Limb shapes are partly human-like, but hands or joints look distinctly mechanical.",
        "Limbs are mostly human-like; fingers are simplified or mechanical joints remain exposed.",
        "Arms and hands look close to human, but substantial mechanical differences remain visible.",
        "Limbs and hands are nearly human-like, with small differences in finger count, shape, or joints.",
    ),
    "P04": (
        "The visible surface is mostly exposed and technical, without skin-like covering.",
        "Large smooth panels cover the body, but the material clearly looks like plastic or metal.",
        "The covering is mixed: some areas are enclosed while many seams or technical parts remain visible.",
        "Most of the body is covered; some areas look skin-like, but the material appears synthetic.",
        "Skin-like covering is visible on major areas, although the artificial material is obvious.",
        "The covering is close to skin-like, with visible seams, shine, or a few technical details remaining.",
    ),
    "P05": (
        "There is no clothing, or visible clothing does not cover the supporting mechanisms.",
        "A decorative clothing element is present, but structural mechanisms remain exposed.",
        "Clothing covers isolated areas, while most mechanisms remain easy to see.",
        "Clothing conceals some structural parts, but mechanisms remain visible in several areas.",
        "Clothing hides most mechanisms, although some structural components are clearly exposed.",
        "Clothing hides almost all structural mechanisms; only small technical details remain visible.",
    ),
    "F01": (
        "A face is absent or appears as a flat surface without readable relief.",
        "A flat display or front panel has only a minimal suggestion of a face.",
        "A face is recognizable, but very simplified; cheeks, jaw, or nasal bridge have little relief.",
        "Some features have volume, but the overall face architecture is schematic or angular.",
        "Facial volume is readable, although major proportions are noticeably stylized or simplified.",
        "Features are close to human facial architecture, with small volume differences still apparent.",
    ),
    "F02": (
        "Eyes are not visible or appear as simple indicators without eye structure.",
        "Eye-like elements are visible but look like flat dots, lenses, or pixels.",
        "Eyes are recognizable, but the iris, pupil, or sclera is simplified or weakly separated.",
        "The iris and pupil are readable, but eye depth or shape looks distinctly artificial.",
        "Sclera, iris, and pupil are distinguishable; depth is limited or glassy.",
        "Eye structure and depth look realistic, with only slight synthetic appearance remaining.",
    ),
    "F03": (
        "The face is a mask or display; visible details do not create expression relief.",
        "Simple facial features are present, but lips and folds are absent or appear drawn.",
        "Some facial relief is visible, yet the expression remains strongly mask-like.",
        "Lips or folds are distinguishable, but expression relief is weak or geometrically simplified.",
        "Several relief details are clear, although the face still looks noticeably artificial.",
        "Lips and folds look plausible, with slight artificiality in the relief remaining.",
    ),
    "F04": (
        "The visible surface looks clearly uniform, glossy, or synthetic.",
        "The surface is mostly smooth, with little texture or tonal variation.",
        "Some matte quality or tonal variation is present, but the texture remains clearly artificial.",
        "Some areas resemble skin, although overall shine or uniformity reveals the material.",
        "The texture is notably skin-like; pores or tonal variation are limited and the material remains discernible.",
        "Pores or tonal variation are visible and the surface is matte; synthetic appearance is faint.",
    ),
    "F05": (
        "Hair, eyebrows, and eyelashes are absent or visibly molded without fiber texture.",
        "Hair-like elements are minimal and appear smooth or molded.",
        "Hair or eyebrows are recognizable, but look like a uniform shape or schematic drawing.",
        "Hair looks like a separate artificial material; individual fibers are barely distinguishable.",
        "A fibrous texture is visible, but the styling or eyebrows still look wig-like or molded.",
        "Hair and eyebrow texture looks plausible, with slight artificiality in some details remaining.",
    ),
    "D01": (
        "No gender-coded design cues are readable in the visible styling.",
        "One weak, ambiguous stylistic cue is present.",
        "Several weak cues suggest gender-coded styling, but remain indeterminate.",
        "Styling is noticeable, but cues are mixed or subdued so its direction is unclear.",
        "The design consistently uses some gender-coded stylistic cues.",
        "Styling is strong and consistent, with a few ambiguous details.",
    ),
    "D02": (
        "No distinct human-associated phenotypic styling cues are readable in the design.",
        "One weak, nonspecific stylistic cue is present.",
        "Several ambiguous cues are noticeable, but do not form a clear styling pattern.",
        "Some features are consistently stylized, although the overall pattern remains mixed.",
        "Styling is visible across several features, without an unambiguous visual system.",
        "Stylized human-associated features are coherent and pronounced; interpretation remains conditional.",
    ),
    "D03": (
        "No stylized age cues are readable in the visible design.",
        "One weak age-related stylistic cue is present.",
        "Several weak cues suggest styling, but the interpretation is ambiguous.",
        "Age styling is noticeable, but its direction or strength is unclear.",
        "The design consistently conveys one stylized age stage.",
        "Age styling is clear and pronounced, with a few ambiguous details remaining.",
    ),
    "E01": (
        "The visible design looks strongly disharmonious or off-putting.",
        "Several strong visual mismatches create a mostly negative impression.",
        "Clear disharmonious features are present despite some successful design choices.",
        "The impression is mixed: harmonious and disharmonious choices are comparable.",
        "The design is broadly harmonious, with some noticeable rough edges.",
        "The design looks convincingly harmonious, with only minor visual flaws.",
    ),
    "E02": (
        "The visible design gives a strong impression of hostility or distance.",
        "Several noticeable cues appear closed-off or detached.",
        "The impression is mostly distant, although some elements look neutral.",
        "The impression is mixed or neutral, with openness and distance cues balanced.",
        "The design appears somewhat welcoming, with a few reserved elements.",
        "Most visible cues appear open and welcoming.",
    ),
    "E03": (
        "The visible design gives a strongly cold, machine-like impression.",
        "Cold or impersonal visual cues predominate.",
        "The design appears mostly machine-like, though a few details soften the impression.",
        "The impression is mixed, with cold and warm styling cues comparable.",
        "The design appears somewhat warm and lively, but machine-like cues remain.",
        "Most details create a warm, responsive impression; synthetic appearance is faint.",
    ),
    "E04": (
        "The visible design looks strongly toy-like or unserious.",
        "The design is highly simplified or decorative and does not look professional.",
        "Unserious visual cues predominate, although the construction looks functional.",
        "The impression is mixed, combining credible and unserious design choices.",
        "The appearance is somewhat competent, but some details reduce credibility.",
        "The design looks professional and reliable, with only minor unserious elements.",
    ),
    "E05": (
        "The visible design gives a strongly unsettling or ominous impression.",
        "Several strong visual cues appear unsettling.",
        "The impression is mostly wary, although some elements look neutral.",
        "The impression is mixed or neutral, with unsettling and reassuring cues balanced.",
        "The appearance is somewhat comfortable and safe, with a few concerning details.",
        "Most details appear reassuring; unsettling impressions are minimal.",
    ),
}

RUBRIC_LEVELS_RU: Final[dict[str, tuple[str, ...]]] = {
    criterion.code: (criterion.anchor_zero_ru, *_INTERMEDIATE_RU[criterion.code], criterion.anchor_seven_ru)
    for criterion in CRITERIA
}
RUBRIC_LEVELS_EN: Final[dict[str, tuple[str, ...]]] = {
    code: (anchors[1], *_INTERMEDIATE_EN[code], anchors[2])
    for code, anchors in _ENGLISH_ANCHORS.items()
}


def format_rubric(language: str = "ru") -> str:
    """Render all provisional ordinal anchors in Russian or English."""
    if language == "ru":
        lines = [
            f"Предварительная рубрика {RUBRIC_VERSION} ({RUBRIC_STATUS}); официальные якоря 0–7 для всех критериев не подтверждены.",
            "Уровни 0–7 порядковые и описательные; разность соседних баллов не считается равным интервалом.",
            "Ставьте null только если нужная область не видна или её нельзя оценить. Видимое отсутствие физического признака оценивайте по якорю 0, не null.",
            "D01–D03 описывают только стилизацию дизайна: не выводите реальную гендерную идентичность, этническую группу или возраст человека.",
            "E01–E05 — субъективное впечатление от изображения, а не фактическая способность робота или реакция конкретного зрителя.",
        ]
        for criterion in CRITERIA:
            lines.append(f"{criterion.code} — {criterion.label_ru}:")
            lines.extend(
                f"  {score} = {description}"
                for score, description in enumerate(RUBRIC_LEVELS_RU[criterion.code])
            )
            if criterion.note_ru:
                lines.append(f"  Примечание: {criterion.note_ru}")
        return "\n".join(lines)
    if language == "en":
        lines = [
            f"Provisional rubric {RUBRIC_VERSION} ({RUBRIC_STATUS}); approved 0–7 anchors for all criteria have not been confirmed.",
            "Levels 0–7 are ordered descriptions; adjacent score differences are not assumed to be equal intervals.",
            "Use null only when the required area is not visible or cannot be assessed. Score visibly absent physical cues at anchor 0, not null.",
            "D01–D03 describe design styling only: never infer a real person's gender identity, ethnic group, or age.",
            "E01–E05 are subjective impressions of the image, not actual robot capability or any viewer's real reaction.",
        ]
        for code in CRITERION_CODES:
            label, _zero, _seven, note = _ENGLISH_ANCHORS[code]
            lines.append(f"{code} — {label}:")
            lines.extend(
                f"  {score} = {description}"
                for score, description in enumerate(RUBRIC_LEVELS_EN[code])
            )
            if note:
                lines.append(f"  Note: {note}")
        return "\n".join(lines)
    raise ValueError("language must be 'ru' or 'en'")
