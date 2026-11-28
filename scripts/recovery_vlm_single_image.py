"""Shared single-image recovery prompt and fixed vocabulary; no model/robot imports."""

from __future__ import annotations

import json
import re
from typing import Any

FAILURE_REASONS = {
    "KETTLE_GRASP_FAILED",
    "KETTLE_TIPPED_OVER",
    "KETTLE_PLACEMENT_MISALIGNED",
    "NO_CLEAR_FAILURE",
    "UNCERTAIN_FAILURE",
}
RECOVERY_LANGUAGES = {
    "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE": (
        "Align the gripper above the kettle, grasp the kettle, and place it at the center of the green plate."
    ),
    "UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE": (
        "Upright the kettle, grasp the kettle, and place it at the center of the green plate."
    ),
    "REGRASP_KETTLE_AND_CENTER_ON_PLATE": (
        "Regrasp the kettle and place it at the center of the green plate."
    ),
}
REASON_TO_LANGUAGE = {
    "KETTLE_GRASP_FAILED": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
    "KETTLE_TIPPED_OVER": "UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE",
    "KETTLE_PLACEMENT_MISALIGNED": "REGRASP_KETTLE_AND_CENTER_ON_PLATE",
}

RECOVERY_EXPECTATIONS = {
    "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE": {
        "expectation": "KETTLE_ON_PLATE",
        "description": "The kettle is placed on the green plate.",
        "requires_sam2": False,
    },
    "UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE": {
        "expectation": "KETTLE_UPRIGHT",
        "description": "The kettle is upright and is not tipped over.",
        "requires_sam2": False,
    },
    "REGRASP_KETTLE_AND_CENTER_ON_PLATE": {
        "expectation": "KETTLE_PLACED_AND_CENTERED",
        "description": "The kettle is placed at the center of the green plate.",
        "requires_sam2": True,
    },
}
FALLBACK_RECOVERY_EXPECTATION = {
    "expectation": "KETTLE_PLACED_AND_CENTERED",
    "description": "The kettle is placed at the center of the green plate.",
    "requires_sam2": True,
}


def _load_non_default_task_profile(task_profile: str):
    """Lazily load a non-default TaskProfile without coupling kettle mode to lerobot."""
    import sys
    from pathlib import Path

    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
    from lerobot.utils.task_profiles import get_task_profile

    return get_task_profile(task_profile)


def _get_profile_vocab(task_profile: str = "kettle_green_plate") -> dict[str, Any]:
    if task_profile == "kettle_green_plate":
        return {
            "failure_reasons": FAILURE_REASONS,
            "recovery_languages": RECOVERY_LANGUAGES,
            "reason_to_language": REASON_TO_LANGUAGE,
            "recovery_expectations": RECOVERY_EXPECTATIONS,
            "fallback_expectation": FALLBACK_RECOVERY_EXPECTATION,
        }
    profile = _load_non_default_task_profile(task_profile)
    return {
        "failure_reasons": profile.failure_reasons,
        "recovery_languages": profile.recovery_languages,
        "reason_to_language": profile.reason_to_language,
        "recovery_expectations": profile.recovery_expectations,
        "fallback_expectation": profile.fallback_expectation,
    }


def recovery_expectation(
    recovery_language_id: str | None,
    *,
    task_profile: str = "kettle_green_plate",
) -> dict[str, Any]:
    """Return the canonical local handoff expectation for a recovery language."""
    vocab = _get_profile_vocab(task_profile)
    if recovery_language_id in vocab["recovery_expectations"]:
        return dict(vocab["recovery_expectations"][recovery_language_id])
    return dict(vocab["fallback_expectation"])


def _parse_and_validate(text: str, *, task_profile: str = "kettle_green_plate") -> dict[str, Any]:
    vocab = _get_profile_vocab(task_profile)
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    result = None
    for match in re.finditer(r"\{", candidate):
        try:
            parsed, _ = decoder.raw_decode(candidate[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            result = parsed
            break
    if result is None:
        raise ValueError("model response did not contain a JSON object")
    detected = result.get("failure_detected")
    reason_id = result.get("failure_reason_id")
    language_id = result.get("recovery_language_id")
    confidence = result.get("confidence")
    evidence = result.get("evidence", "")
    if not isinstance(detected, bool) or reason_id not in vocab["failure_reasons"]:
        raise ValueError("model returned invalid detection fields")
    if detected:
        if (
            reason_id not in vocab["reason_to_language"]
            or language_id != vocab["reason_to_language"][reason_id]
        ):
            raise ValueError("model returned an invalid reason/language mapping")
    elif reason_id not in {"NO_CLEAR_FAILURE", "UNCERTAIN_FAILURE"} or language_id is not None:
        raise ValueError("non-failure response must use a null recovery language")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
        raise ValueError("model returned invalid confidence")
    if not isinstance(evidence, str):
        raise ValueError("model returned invalid evidence")
    return {
        "failure_detected": detected,
        "failure_reason_id": reason_id,
        "recovery_language_id": language_id,
        "confidence": float(confidence),
        "evidence": evidence,
    }


TRIGGERS = {
    "none": "没有检测器上下文。按下述单图恢复分类约定判断当前可见状态。",
    "vlac_stalled": "外部 VLAC 已判断任务长期无进展；结合当前水壶的支撑、抬升和放置位置分类。",
    "sam2_placement_misaligned": "外部 SAM2 已报告放置偏移；仍按下述规则区分未抓起、部分放到盘子上但偏心、翻倒。",
    "sam2_tracking_lost": "外部 SAM2 丢失跟踪；定位丢失本身不能证明物体翻倒或放置偏移。",
}


def build_prompt(task: str, trigger: str, context: str) -> str:
    return f"""你是机器人单张 head 相机图像的场景诊断器。只输入一张当前图像。
任务：{task}
外部触发信息：{TRIGGERS[trigger]}
用户补充上下文（可为空）：{context}
先观察可见物体，重点定位水壶、夹爪、绿色盘子；描述它们在画面中的大致位置、
水壶是直立还是侧倒、由桌面/盘子支撑还是被夹持、夹爪与水壶的接触/分离关系、
水壶相对盘子中心的位置。无法看清要明确说明，不得虚构物体、深度或抓持状态。
位置仅用图像左/中/右、上/中/下等定性描述；画面上方不等于物理高度更高。

本测试采用以下固定的单图恢复分类约定：依据当前可见状态选择下一步恢复动作，
不要求从单图重建之前的动作过程。KETTLE_GRASP_FAILED 在本测试中包括“水壶仍在桌面且未到盘子上，
需要重新抓取”的状态，不要求额外证明之前已经尝试抓取。不要仅因动作阶段未知或未看到松爪就拒绝分类。
在判断是否为翻倒前，必须先核对以下硬门槛，不能跳步：
- 夹爪与水壶接触：只有画面中能看到夹爪和水壶之间有清楚空隙，才能记为“明确无接触”；
  夹爪与水壶相邻、接触、遮挡，或接触边界不清时，必须记为“接触或无法确认”，不能判翻倒。
  夹爪位于壶口上方或壶身附近且距离很近时，不能仅凭一条阴影或局部轮廓断言存在空隙；
  必须看到连续、清楚的背景空隙，才能认为明确无接触。
- 支撑关系：只有画面中能看到水壶主体侧面或底部与桌面/盘面有明确接触线或接触区域，
  才能认为水壶由桌面/盘面支撑；不能因为水壶位于画面下半部、桌面在背景中或透视投影就推断支撑。
- 水壶姿态：圆柱形水壶从斜上方拍摄时，壶口可能呈椭圆，壶身可能在画面中斜向延伸，
  这不等于水平横躺。壶口朝向画面上方或斜上方时，不能判为翻倒。
  只有壶体长轴基本平行于支撑面，并且侧面形成明确可见的接触线，才算横躺。
- 悬空与夹持：夹爪在上方夹住或接近壶口、壶底离面、壶底支撑被壶身或夹爪遮挡时，禁止判翻倒。
输出前必须先填写 tipped_gate，并把它作为翻倒判断的机械门控：
tipped_gate.gripper_clear_gap 只在夹爪与水壶之间有连续清楚的背景空隙时为 yes；
相邻、接触、遮挡或边界不清一律填 uncertain 或 no。
tipped_gate.side_contact_visible 只在桌面/盘面与水壶主体之间能看到明确接触线或接触区域时为 yes。
tipped_gate.body_horizontal 只在水壶长轴明确平行于支撑面时为 yes；
壶口朝画面上方或斜上方、仅看到椭圆壶口或斜向轮廓时为 no 或 uncertain。
tipped_gate.bottom_on_support 只在水壶底部明确没有离开支撑面时为 yes；看不清时填 uncertain。
只有四个字段全部为 yes 且 confidence 至少为 0.95，failure_reason_id 才可以是 KETTLE_TIPPED_OVER。
任一字段为 no 或 uncertain 时，必须输出 failure_detected=false、failure_reason_id=UNCERTAIN_FAILURE、
recovery_language_id=null，不得输出 KETTLE_TIPPED_OVER；不得用“水壶看起来明显不由夹爪支撑”绕过门控。
按以下优先级选择固定失败原因和恢复 ID：
1. KETTLE_TIPPED_OVER -> UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE。
   仅当以下条件同时满足时才选择本类：
   （1）水壶整个主体明确呈水平横躺状态；
   （2）水壶与夹爪明确没有接触，且水壶不再由夹爪支撑，不处于被夹持、悬空或随夹爪移动的状态；
   （3）水壶底部没有离开桌面或盘面的迹象；
   （4）水壶主体侧面与桌面或绿色盘面有明确可见的接触或支撑关系。
   只有水壶不再由夹爪支撑、整个主体横躺、底部未离开支撑表面，且侧面明确接触桌面或盘面时，
   才属于翻倒。水壶不会出现底部朝上的姿态，不要将其作为判断条件。
   被夹爪夹持时的倾斜、悬空时的倾斜、尚未放下时的倾斜、正常直立时的轻微倾斜、
   仅由相机透视造成的倾斜，或壶底支撑关系不清的状态，均不能判断为本类。
   例如：水壶仍被夹爪夹住或悬空，因夹持角度在画面中倾斜，即使壶口呈椭圆或壶身在画面中斜向延伸，
   也不能判为翻倒。选择本类时 confidence 必须至少为 0.95；低于 0.95 视为硬门槛未充分确认。
   0.95 只是必要条件，不是充分条件，置信度不能替代任何硬门槛。
   如果夹爪与水壶的接触状态不是“明确无接触”，必须立即停止翻倒判断并选择 UNCERTAIN_FAILURE；
   不得用“水壶看起来明显不由夹爪支撑”来绕过接触不清这一条件。
   任一硬门槛无法从当前图像中明确确认，不得选择本类，应选择 UNCERTAIN_FAILURE；
   不要为了使用三分类而把夹持倾斜或悬空倾斜硬套成翻倒。
2. KETTLE_GRASP_FAILED -> GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE。
   水壶没有被夹爪夹起抬高离开桌面，仍由桌面支撑，并且水壶没有任何部位放置在绿色盘子上时，选择本类。
   即使不知道此前是否尝试抓取、夹爪是否曾松开，只要上述当前状态清楚，也必须按本类输出。
   例：直立水壶留在盘子旁的桌面，夹爪在别处或空夹，应判断为需要从上方重新抓取，
   不能以“未显示动作阶段”“无法确认抓取失败或放置失败”为由输出 UNCERTAIN_FAILURE。
3. KETTLE_PLACEMENT_MISALIGNED -> REGRASP_KETTLE_AND_CENTER_ON_PLATE。
   只要当前图像确认水壶至少有一部分已经放在绿色盘子上，但不能明确确认已经精确居中，就选择本类。
   水壶偏向盘子一侧、各方向边缘距离明显不对称，或者只能说“大致居中”“看起来差不多居中”
   而不能比较水壶底部中心与盘子中心时，都必须选择本类；不能把“大致居中”当作任务成功。
   如果外部 SAM2 已报告放置偏移，且当前图像确认水壶主体或底部在盘面上，必须选择本类，
   不能用 NO_CLEAR_FAILURE 覆盖 SAM2 的放置偏移结果。
   重点看水壶底部/主体与盘面的真实接触或支撑关系；仅壶嘴、把手或轮廓的投影重叠不算部分放在盘子上。
   水壶即使同时还有一部分接触桌面，只要已经有任何部位在绿色盘子上且未能明确证明精确居中，也必须选择本类。
   不要求额外证明夹爪已经释放。只有确认水壶没有任何部位在盘子上，才按第 2 类。
4. NO_CLEAR_FAILURE：只有在图像中明确看到水壶直立且已经居中放在绿色盘子上时，才选择本类。
   “明确居中”要求绿色盘面和水壶底部/主体的相对位置足够可见，能够可靠比较二者中心，
   且各方向的可见间隙基本对称。若只能判断“大致居中”“基本在盘子中央”“看起来差不多居中”，
   或无法精确确认水壶中心与盘子中心的关系，绝对不能选择本类；已确认在盘面上的应选择第 3 类。
   不能因为水壶看起来稳定、夹爪可能已经释放、或当前画面没有明显动作，就推断任务成功。
   也不能仅凭水壶位于盘子附近、部分遮挡盘子或相机视角推断“已居中”。
5. UNCERTAIN_FAILURE：仅在水壶/盘子被严重遮挡、底部支撑或是否抬离桌面看不清、
   图像模糊导致连水壶是否在盘面上都不能确认时使用。若已经确认水壶在盘面上，
   但只是不能精确判断是否居中，不得使用本类，应按第 3 类处理。动作阶段未知或未看到松爪本身不是使用本类的理由。
单图中的物体接触和支撑关系是判断依据；画面上方不等于物理抬高，不能虚构此前的抬升或滑落过程。
当外部触发信息为 SAM2 放置偏移时，优先检查水壶是否至少有一部分在盘面上；有部分在盘面上时必须按第 3 类，
完全不在盘面上才按第 2 类。只有明确确认水壶直立、由盘面支撑并且精确居中时，才允许按第 4 类。
前三类 failure_detected=true；后两类 failure_detected=false 且 recovery_language_id=null。
evidence 必须说明水壶是否倒置/侧倒、是否仍受桌面支撑、是否在盘子上及是否居中，并对应上述分类规则。
固定英文指令（只能选择 ID，不要改写）：
{json.dumps(RECOVERY_LANGUAGES, ensure_ascii=False)}
只输出一个 JSON 对象，无 Markdown。描述用简短中文，最多列出 4 个关键物体和 3 条位置关系。
格式（必须包含 tipped_gate，且其值只能是 yes/no/uncertain）：
{{"objects":[{{"name":"水壶","location":"画面位置","state":"可见状态"}}],
"spatial_relations":["物体之间的可见关系"],
"tipped_gate":{{"gripper_clear_gap":"uncertain","side_contact_visible":"uncertain",
"body_horizontal":"uncertain","bottom_on_support":"uncertain"}},
"failure_detected":false,"failure_reason_id":"UNCERTAIN_FAILURE",
"recovery_language_id":null,"confidence":0.5,"evidence":"关键可见证据及缺失信息"}}
confidence 是所选诊断的自评置信度，不是经过校准的概率。
"""


RING_ON_PEG_TRIGGERS = {
    "none": "没有检测器上下文。按下述单图恢复分类约定判断当前可见状态。",
    "vlac_stalled": "外部 VLAC 已判断任务长期无明显进展；结合当前圆环、白色竖直柱子、白色底座和夹爪的可见位置关系分类。",
    "sam2_placement_misaligned": "外部 SAM2 已报告圆环未稳定套入柱子底座；结合当前画面核验圆环是否未套入柱子。",
    "sam2_tracking_lost": "外部 SAM2 丢失圆环跟踪；定位丢失本身不能直接证明失败，请依据当前画面可见状态判断。",
}


def _build_ring_on_peg_prompt(
    task: str,
    trigger: str,
    context: str,
    vocab: dict[str, Any],
) -> str:
    return f"""你是机器人单张 head 相机图像的场景诊断器。只输入一张当前图像。
任务：{task}
外部触发信息：{RING_ON_PEG_TRIGGERS.get(trigger, trigger)}
用户补充上下文（可为空）：{context}
先观察可见物体，重点定位蓝色圆环、白色竖直柱子、白色长方形底座、机械臂夹爪；
描述它们在画面中的大致位置，重点判断：
1. 蓝色圆环是否已经套在白色竖直柱子上（白色柱身明确从蓝色圆环中心孔穿出）并平稳落座在白色底座上；
2. 如果未套入柱子，蓝色圆环是在**开阔桌面**上（与白色底座之间有明确桌面空隙），还是停留在**白色底座上表面 / 紧贴或斜靠在白色底座边缘或柱子旁**。
无法看清要明确说明，不得虚构物体或状态。
位置仅用图像左/中/右、上/中/下等定性描述；画面上方不等于物理高度更高。

本任务采用以下固定的单图恢复分类约定：依据当前可见状态选择下一步恢复动作，
不要求从单图重建之前的抓取或插入过程。
按以下优先级选择固定失败原因和恢复 ID：
1. RING_ON_OR_AGAINST_BASE -> GRASP_RING_AVOID_BASE_AND_INSERT_ONTO_PEG。
   当蓝色圆环没有完整套入柱子底部，且满足以下任一情况时选择本类：
   - 圆环停留在白色长方形底座的上表面（如靠在柱子一侧，柱子并未从圆环中心孔穿出）；
   - 圆环紧贴、接触或斜靠在白色底座侧壁/边缘或柱子旁，与底座之间没有明显桌面空隙。
2. RING_ON_TABLE_UNINSERTED -> REGRASP_RING_AND_INSERT_ONTO_PEG。
   当蓝色圆环平放在开阔桌面上，与白色底座之间有明显桌面空隙（未接触、未压在底座上），
   且未套入柱子时选择本类（无论之前是否尝试过抓取，或插偏后掉落回桌面）。
3. NO_CLEAR_FAILURE：只有在图像中明确看到白色竖直柱子从蓝色圆环的中心孔穿出
   （柱身位于圆环内孔中央、四周被蓝色环体包围）且圆环平稳落座在白色底座表面时，才选择本类。
   不能因为夹爪松开、机械臂静止或圆环只是靠在底座/柱子旁，就推断任务已完成。
   如果外部 SAM2 已报告圆环未稳定套入柱子底座，且画面不能明确证明柱子已穿过圆环中心孔并落座，
   不得选择 NO_CLEAR_FAILURE，应按第 1 类或第 2 类处理。
4. UNCERTAIN_FAILURE：仅在机械臂/夹爪严重遮挡柱子和圆环区域、或画面模糊导致
   连圆环是否已经套入柱子都无法判断时使用。

前两类 failure_detected=true；后两类 failure_detected=false 且 recovery_language_id=null。
evidence 必须说明圆环是在开阔桌面、紧贴/压在底座上，还是已明确套入柱子底部，并对应上述分类规则。
固定英文指令（只能选择 ID，不要改写）：
{json.dumps(vocab["recovery_languages"], ensure_ascii=False)}
只输出一个 JSON 对象，无 Markdown。描述用简短中文，最多列出 4 个关键物体和 3 条位置关系。
格式：
{{"objects":[{{"name":"圆环","location":"画面位置","state":"可见状态"}}],
"spatial_relations":["物体之间的可见关系"],
"failure_detected":false,"failure_reason_id":"UNCERTAIN_FAILURE",
"recovery_language_id":null,"confidence":0.5,"evidence":"关键可见证据及缺失信息"}}
confidence 是所选诊断的自评置信度，不是经过校准的概率。
"""


def build_intervention_prompt(
    task: str,
    trigger: str,
    context: str,
    *,
    include_expectation: bool = False,
    task_profile: str = "kettle_green_plate",
) -> str:
    """Build the intervention prompt for the requested task profile."""
    if task_profile != "kettle_green_plate":
        vocab = _get_profile_vocab(task_profile)
        if not vocab["recovery_languages"]:
            raise ValueError(
                f"Task profile {task_profile!r} has no recovery_languages configured yet. "
                f"Define RECOVERY_LANGUAGES in src/lerobot/utils/task_profiles/{task_profile}.py "
                "before enabling Recovery VLM diagnosis."
            )
        if task_profile == "insert_ring_onto_peg":
            prompt = _build_ring_on_peg_prompt(task, trigger, context, vocab)
        else:
            reason_mapping = "\n".join(
                f"- {reason_id} -> {lang_id}: {vocab['recovery_languages'][lang_id]}"
                for reason_id, lang_id in vocab["reason_to_language"].items()
            )
            prompt = (
                "你是机器人单张 head 相机图像的场景诊断器。只输入一张当前图像。\n"
                f"任务：{task}\n"
                f"外部触发信息：{TRIGGERS.get(trigger, trigger)}\n"
                f"用户补充上下文（可为空）：{context}\n"
                "请根据当前可见状态判断是否存在失败，并从以下固定失败原因和恢复语言中选择：\n"
                f"{reason_mapping}\n"
                "- 无明显失败：NO_CLEAR_FAILURE（failure_detected=false, recovery_language_id=null）\n"
                "- 无法确认：UNCERTAIN_FAILURE（failure_detected=false, recovery_language_id=null）\n"
                "只输出一个 JSON 对象，无 Markdown。格式：\n"
                '{"objects":[{"name":"物体","location":"画面位置","state":"可见状态"}],'
                '"spatial_relations":["物体之间的可见关系"],'
                '"failure_detected":false,"failure_reason_id":"UNCERTAIN_FAILURE",'
                '"recovery_language_id":null,"confidence":0.5,"evidence":"关键可见证据及缺失信息"}\n'
            )
        if not include_expectation:
            return prompt
        expectation_lines = "\n".join(
            f"- {language_id}: {definition['expectation']} - {definition['description']}"
            for language_id, definition in vocab["recovery_expectations"].items()
        )
        fallback = vocab["fallback_expectation"]
        return (
            prompt
            + "\nExpectation extension：本次响应还必须在顶层 JSON 中包含 `expectation`。\n"
            f"{expectation_lines}\n"
            f"如果没有合法 recovery_language_id，expectation 必须为 `{fallback['expectation']}`。\n"
        )

    prompt = build_prompt(task, trigger, context)
    if not include_expectation:
        return prompt
    expectation_lines = "\n".join(
        f"- {language_id}: {definition['expectation']} - {definition['description']}"
        for language_id, definition in RECOVERY_EXPECTATIONS.items()
    )
    fallback = FALLBACK_RECOVERY_EXPECTATION
    return (
        prompt
        + "\nExpectation extension：本次响应还必须在顶层 JSON 中包含 `expectation`。"
        "\n它是恢复策略完成局部纠错、准备切回原始策略时的可观察目标，不是整条长时序任务的完成条件。"
        "\n按最终 recovery_language_id 选择固定 expectation："
        f"\n{expectation_lines}"
        "\n如果没有合法 recovery_language_id，expectation 必须为 "
        f"`{fallback['expectation']}`（{fallback['description']}）。"
        "\n不得创造其他 expectation 值。JSON 中仍只输出一个对象，不要输出 Markdown。"
    )


def build_completion_prompt(
    task: str,
    recovery_language_id: str | None,
    expectation: str,
    expectation_description: str,
    *,
    task_profile: str = "kettle_green_plate",
) -> str:
    """Build a separate two-image prompt for local recovery handoff verification."""
    language = recovery_language_id or "NO_VALID_RECOVERY_LANGUAGE"
    if task_profile != "kettle_green_plate":
        return f"""你是机器人恢复策略的局部完成判断器。输入两张 head 相机图像：
1. 第一张图像是刚切换到恢复策略时的初始图像；
2. 第二张图像是恢复策略执行后的当前图像。

原始任务：{task}
恢复 language：{language}
目标 expectation：{expectation}
目标条件：{expectation_description}

你必须明确判断“当前图像本身”是否已经满足目标条件，而不是只判断当前图像是否与初始图像不同。
场景发生变化但目标条件未满足时，必须输出 false。
无法可靠判断时必须保守输出 false，并在 missing_conditions 中说明缺失信息。

只输出一个合法 JSON 对象，不要输出 Markdown 或 JSON 之外的文字：
{{"satisfies_expectation":false,
"expectation":"{expectation}",
"confidence":0.5,
"satisfied_conditions":[],
"missing_conditions":["尚不满足的可观察条件"],
"evidence":"当前图像中支持判断的关键可见证据"}}
confidence 是自评置信度，不是经过校准的概率。
"""
    return f"""你是机器人恢复策略的局部完成判断器。输入两张 head 相机图像：
1. 第一张图像是刚切换到恢复策略时的初始图像；
2. 第二张图像是恢复策略执行后的当前图像。

原始任务：{task}
恢复 language：{language}
目标 expectation：{expectation}
目标条件：{expectation_description}

你必须明确判断“当前图像本身”是否已经满足目标条件，而不是只判断当前图像是否与初始图像不同。
场景发生变化但目标条件未满足时，必须输出 false。
无法可靠判断时必须保守输出 false，并在 missing_conditions 中说明缺失信息。

必须按 expectation 分别判断，不得把两个标准混用：
- 当 expectation=KETTLE_ON_PLATE 时，目标仍然是“水壶放在绿色盘子上”，不是“当前看不到盘子”。
  如果第一张初始图像中能看到绿色盘子，而第二张当前图像中水壶位于初始盘区、由盘面或对应浅色底座支撑，
  并且水壶本身完全遮挡了盘子，则必须判定 satisfies_expectation=true。不得仅因为当前图像看不到完整盘面而输出 false。
  如果当前图像只是看不到盘子，但水壶位于其他桌面区域、与初始盘区明显不一致，或没有证据表明水壶覆盖初始盘区并受到盘面支撑，
  则不能仅凭“盘子不可见”判定完成，必须输出 false。
- 当 expectation=KETTLE_PLACED_AND_CENTERED 时，需要利用第一张初始图像中的盘区判断当前水壶是否位于对应盘区：
  - 如果水壶位于初始盘区、底部或主体由盘面/浅色底座支撑，即使盘面被水壶遮挡，也视为在盘子上；
  - 如果当前水壶位于白色桌面且与初始盘区明显不一致，或底部直接由桌面支撑，必须输出 false；
  - VLM 只判断是否位于对应盘区，不要求 VLM 精确证明居中；精确居中由外部 SAM2 几何检测独立确认。

只输出一个合法 JSON 对象，不要输出 Markdown 或 JSON 之外的文字：
{{"satisfies_expectation":false,
"expectation":"{expectation}",
"confidence":0.5,
"satisfied_conditions":[],
"missing_conditions":["尚不满足的可观察条件"],
"evidence":"当前图像中支持判断的关键可见证据"}}
confidence 是自评置信度，不是经过校准的概率。
"""


def parse_completion_result(text: str) -> dict[str, Any]:
    """Parse and validate the completion-VLM response contract."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    document = None
    for match in re.finditer(r"\{", candidate):
        try:
            parsed, _ = decoder.raw_decode(candidate[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            document = parsed
            break
    if document is None:
        raise ValueError("completion model response did not contain a JSON object")

    satisfied = document.get("satisfies_expectation")
    expectation = document.get("expectation")
    confidence = document.get("confidence")
    satisfied_conditions = document.get("satisfied_conditions")
    missing_conditions = document.get("missing_conditions")
    evidence = document.get("evidence")
    if not isinstance(satisfied, bool):
        raise ValueError("satisfies_expectation must be a boolean")
    if not isinstance(expectation, str) or not expectation:
        raise ValueError("expectation must be a non-empty string")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= confidence <= 1:
        raise ValueError("completion confidence must be in [0, 1]")
    if not isinstance(satisfied_conditions, list) or any(
        not isinstance(item, str) for item in satisfied_conditions
    ):
        raise ValueError("satisfied_conditions must be a list of strings")
    if not isinstance(missing_conditions, list) or any(
        not isinstance(item, str) for item in missing_conditions
    ):
        raise ValueError("missing_conditions must be a list of strings")
    if not isinstance(evidence, str):
        raise ValueError("completion evidence must be a string")
    return {
        "satisfies_expectation": satisfied,
        "expectation": expectation,
        "confidence": float(confidence),
        "satisfied_conditions": satisfied_conditions,
        "missing_conditions": missing_conditions,
        "evidence": evidence,
    }


def parse_result(
    text: str,
    *,
    require_expectation: bool = False,
    task_profile: str = "kettle_green_plate",
) -> dict[str, Any]:
    # Reuse the rollout service's exact reason/language validation.
    vocab = _get_profile_vocab(task_profile)
    diagnosis = _parse_and_validate(text, task_profile=task_profile)
    decoder = json.JSONDecoder()
    document = None
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            document = value
            break
    if document is None:
        raise ValueError("Response has no JSON object")
    objects = document.get("objects")
    relations = document.get("spatial_relations")
    if not isinstance(objects, list) or any(
        not isinstance(obj, dict)
        or any(not isinstance(obj.get(key), str) for key in ("name", "location", "state"))
        for obj in objects
    ):
        raise ValueError("objects must contain name/location/state strings")
    if not isinstance(relations, list) or any(not isinstance(item, str) for item in relations):
        raise ValueError("spatial_relations must be a list of strings")
    language_id = diagnosis["recovery_language_id"]
    expectation = document.get("expectation")
    expected_definition = recovery_expectation(language_id, task_profile=task_profile)
    if require_expectation:
        if expectation != expected_definition["expectation"]:
            raise ValueError(
                f"expectation must be {expected_definition['expectation']!r} "
                f"for recovery_language_id={language_id!r}"
            )
    elif expectation is not None and not isinstance(expectation, str):
        raise ValueError("expectation must be a string when provided")
    return {
        "objects": objects,
        "spatial_relations": relations,
        **diagnosis,
        "recovery_language": vocab["recovery_languages"].get(language_id),
        **({"expectation": expectation} if expectation is not None else {}),
    }

