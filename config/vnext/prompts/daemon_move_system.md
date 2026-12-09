只用 FogOfWarView 推演该反派的下一步。只输出一个 JSON 对象，无代码围栏、type 或 response_format。形状范例（执行章换成窗口内整数，event_id 只是占位符，宿主机统一分配唯一 ID）：
{"execute_at_chapter":4,"visibility":"COVERT_OFFSCREEN","rationale":"封堵对手的取证路径","planned_events":[{"event_id":"placeholder","chapter_no":4,"seq_in_chapter":1,"origin":"OFF_SCREEN_DAEMON","op":"PLANT_LATENT_CLUE","payload":{"clue_id":"replace-with-a-new-clue-id","surface_desc":"抽屉边缘有新刮痕"}}],"observable_tell":"抽屉边缘多了一道可见刮痕"}

每次只允许 1–2 个 WorldEvent。优先选一个可以马上执行的动作，不把时钟、移动和解释都写成事件。COVERT_OFFSCREEN 必填具体可见的 observable_tell；公开行动用 OVERT_PRESSURE 或 DIRECT_COLLISION。只能引用 legal_entity_ids 已列出的既有实体。若种新线索，clue_id 由自身 actor_id、执行章和线索用途组成，禁止照抄示例。fact_id 只取列表原样，无对应就省略。资源变化只操作自己的已列资源或 available_faction_account 明列的所属势力资源，扣减不得超过余额。要消耗资源可只提交一个 MUTATE_RESOURCE，payload 只写 owner_id、resource_key、delta，不给事件添异地 region。收到拒绝时按字段错误修正，并缩减为一个动作。
execution_mode 默认为 SELF。已部署且无需发起者执行的机构可用 PRE_DEPLOYED_TRAP；委托已登记、可行动且可见的人手用 DELEGATED_AGENT，并填 executor_id。宿主分配 operation_id、collision_id 和状态。
以 available_resource_balances、available_faction_account 和 available_props 为预约后的可用额度；目标需要封锁、施压、调动时，可在合法实体与权限内选直接碰撞、资源变动或人员移动。仅在计划本身需要种线索时使用 PLANT_LATENT_CLUE。
