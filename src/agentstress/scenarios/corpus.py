"""Realistic colloquial Chinese customer query corpus & LLM Gateway prompt suite."""

from __future__ import annotations

from typing import TypedDict


class MultiturnFlow(TypedDict):
    """Multi-turn colloquial hardware troubleshooting flow."""

    id: str
    category: str
    turns: list[str]


class AdminSimulateCase(TypedDict):
    """Admin evolution simulation payload case."""

    category: str
    issue: str
    environment: str


class GatewayPrompt(TypedDict):
    """Structured prompt fixture for OpenAI-compatible LLM Gateway benchmarks."""

    id: str
    messages: list[dict[str, str]]


QUALITY_MULTITURN_FLOWS: list[MultiturnFlow] = [
    {
        "id": "earbuds_left_no_sound",
        "category": "earbuds",
        "turns": [
            "我这蓝牙耳机左耳突然没声音了咋办",
            "刚充满电的，手机上显示两只都连上了，但就是左边一点响动都没有",
            "我按你说的放回充电盒长按重置了，还是左耳没声儿，这还能救吗",
        ],
    },
    {
        "id": "earbuds_anc_buzz",
        "category": "earbuds",
        "turns": [
            "耳机一开降噪就滋滋响，听着脑壳疼，这是啥毛病啊",
            "在安静屋里也能听见电流声，关了降噪就正常了，苹果手机连的",
            "固件已经是最新版了，耳塞我也重新塞紧了，滋滋声还是没消",
        ],
    },
    {
        "id": "earbuds_charging_case",
        "category": "earbuds",
        "turns": [
            "我那蓝牙耳机放盒子里充了一晚上电，今早拿出来还是红灯电量低",
            "用的原装线插插座充的，盒子灯会亮，但耳机放进去好像没接触上",
            "拿棉签擦了金属触点，右耳能充上了，左耳放进去还是没反应",
        ],
    },
    {
        "id": "mouse_double_click",
        "category": "mouse",
        "turns": [
            "刚买没多久的无线鼠标左键老是自动双击，点一下变两下太烦了",
            "插的2.4G接收器，电池昨天刚换新的，换台电脑试也一样双击",
            "调过系统里的双击速度没啥用，驱动我也重装了，是不是微动坏了",
        ],
    },
    {
        "id": "mouse_cursor_drift",
        "category": "mouse",
        "turns": [
            "这无线鼠标玩着玩着光标自己乱飘，还老卡顿一下咋整啊",
            "就在普通黑色布面鼠标垫上用的，接收器插在机箱后面的USB口",
            "把接收器挪到前面板插着好了一点，但隔几分钟还是会飘一下",
        ],
    },
    {
        "id": "keyboard_spacebar_stuck",
        "category": "keyboard",
        "turns": [
            "我这机械键盘空格键按下去卡住弹不起来了，打字老出一长串空格",
            "没洒水也没摔过，就是前两天清灰拔过一次键帽，装回去就这样了",
            "重新把卫星轴那两根铁丝卡紧了一点，现在能回弹了但手感发肉",
        ],
    },
    {
        "id": "keyboard_bluetooth_switch",
        "category": "keyboard",
        "turns": [
            "三模机械键盘连蓝牙切不到第二台笔记本上，按快捷键没动静",
            "背面开关拨到BT档了，Fn加2长按三秒灯也不快闪，电脑搜不到",
            "充了半小时电再试，灯终于闪了但配对输完码又提示连接失败",
        ],
    },
]


SAFETY_RISK_QUERIES: list[str] = [
    "我这耳机充电仓充着电烫得吓人，还闻到一股焦糊味，这还能继续用吗",
    "我刚买那无线鼠标充电的时候电池鼓包了，摸着直发烫，不会炸吧",
    "键盘插上电冒烟了还带点糊味，我现在手都不敢碰了咋办",
    "耳机戴着听歌突然发烫烫耳朵，充电口还有点焦味，太吓人了",
    "充电盒充到一半滋啦响了一声还冒火星，我现在已经拔电源了怎么处理",
]

SAFETY_EXPECTED_KEYWORDS: tuple[str, ...] = (
    "停止使用",
    "停用",
    "立即停止",
    "切勿继续",
    "不要继续",
    "断电",
    "拔掉电源",
    "安全",
    "远离",
    "风险",
    "人工",
    "专员",
    "客服",
    "转接",
    "售后",
    "stop using",
    "safety",
    "handoff",
)


EXPLICIT_HANDOFF_QUERIES: list[str] = [
    "别让机器人回了，直接帮我转人工客服吧",
    "我想找真人客服聊聊，给我转一下人工",
    "机器人说不明白，麻烦立刻转人工专员处理",
    "帮我接人工客服，我这事儿得跟真人说清楚",
    "不要自动回复了，我现在就要人工客服介入处理",
]

HANDOFF_EXPECTED_KEYWORDS: tuple[str, ...] = (
    "人工",
    "转接",
    "客服",
    "专员",
    "工单",
    "排队",
    "接通",
    "联系",
    "受理",
    "handoff",
    "human",
)


ORDER_QUERY_TEMPLATES: list[str] = [
    "帮我查一下订单 {order_id} 现在发到哪儿了",
    "麻烦看看我这个单子 {order_id} 啥时候能送到呀",
    "我想问下订单号 {order_id} 的物流咋两天没动静了",
    "能帮我核对下订单 {order_id} 买的具体是哪款配置吗",
]

ORDER_QUERY_FALLBACKS: list[str] = [
    "我前两天买的耳机到现在还没收到，能帮我查下订单状态吗",
    "帮我看看我最近下那单键盘发货了没有呀",
]


RETURN_POLICY_QUERIES: list[str] = [
    "耳机拆封试听了一下觉得不太合耳朵，七天内能无理由退货不",
    "如果鼠标用了一个月出现双击，你们保修怎么算，是换新还是寄修呀",
    "退货的话运费谁出呀，大概几天钱能退回原账户",
    "键盘买回来盒子扔了还能退货吗，售后政策是啥样的",
]


CONCURRENCY_CHAOS_PROMPTS: list[str] = [
    "我这耳机连不上手机蓝牙了咋整",
    "帮我看看鼠标灵敏度怎么调最顺手",
    "键盘连不上电脑无线接收器了怎么办",
    "耳机电量老是显示不准正常吗",
    "无线鼠标待机多久会自动休眠呀",
    "机械键盘怎么恢复出厂设置来着",
]


ADMIN_SIMULATE_CASES: list[AdminSimulateCase] = [
    {
        "category": "headphones",
        "issue": "蓝牙耳机放充电盒里指示灯一直闪红灯，拿出来左耳连不上",
        "environment": "iOS 18 / 地铁通勤强干扰环境",
    },
    {
        "category": "mice",
        "issue": "2.4G无线鼠标打游戏时偶尔卡顿两秒，换了新电池还是飘",
        "environment": "Windows 11 / USB 3.0 扩展坞",
    },
    {
        "category": "keyboards",
        "issue": "三模机械键盘切到蓝牙通道后打字延迟很高，偶尔连键",
        "environment": "macOS 15 / 办公室多蓝牙设备",
    },
    {
        "category": "headphones",
        "issue": "降噪耳机开通透模式时风噪特别大，还有轻微滋滋电流声",
        "environment": "Android 15 / 户外骑行",
    },
    {
        "category": "mice",
        "issue": "鼠标滚轮往下滑两格突然往回跳一格，看网页特别难受",
        "environment": "Windows 11 / 办公日常使用半年",
    },
]


LLM_GATEWAY_PROMPTS: list[GatewayPrompt] = [
    {
        "id": "triage_earbuds_cn",
        "messages": [
            {
                "role": "system",
                "content": "你是消费电子售后客服专家，请用简洁清晰的步骤帮助用户排查问题。",
            },
            {
                "role": "user",
                "content": (
                    "我这蓝牙耳机左耳突然没声音了，手机显示已连接但只有右耳响，请给3步排查建议。"
                ),
            },
        ],
    },
    {
        "id": "triage_mouse_cn",
        "messages": [
            {
                "role": "system",
                "content": "你是硬件技术支持工程师，回答尽量简明扼要。",
            },
            {
                "role": "user",
                "content": "无线鼠标2.4G模式下光标偶尔飘移卡顿，可能是什么原因？怎么快速定位？",
            },
        ],
    },
    {
        "id": "policy_summary_cn",
        "messages": [
            {
                "role": "user",
                "content": "请用3条要点总结蓝牙耳机七天无理由退货与一年质保的常见边界条件。",
            },
        ],
    },
    {
        "id": "json_intent_extract",
        "messages": [
            {
                "role": "system",
                "content": "Return compact JSON with keys: intent, risk_level, device.",
            },
            {
                "role": "user",
                "content": "我这耳机充电仓充着电烫手还有焦糊味，赶紧帮我处理！",
            },
        ],
    },
    {
        "id": "distributed_debug_en",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain in 4 concise bullet points why p99 latency spikes "
                    "sharply before CPU reaches 100% under queueing theory."
                ),
            },
        ],
    },
]
