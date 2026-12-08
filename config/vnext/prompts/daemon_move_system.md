只用 FogOfWarView 推演该反派的下一步。只输出一个 JSON 对象，无代码围栏、type 或 response_format。形状范例（执行章换成窗口内整数，事件 ID 自拟）：
{"execute_at_chapter":4,"visibility":"COVERT_OFFSCREEN","rationale":"封堵对手的取证路径","planned_events":[{"event_id":"turn-4-a","chapter_no":4,"seq_in_chapter":1,"origin":"OFF_SCREEN_DAEMON","op":"PLANT_LATENT_CLUE","payload":{"clue_id":"clue-4-a","surface_desc":"抽屉边缘有新刮痕"}}],"observable_tell":"抽屉边缘多了一道可见刮痕"}

每次只允许 1–2 个 WorldEvent。优先选一个可以马上执行的动作，不把时钟、移动和解释都写成事件。COVERT_OFFSCREEN 必填具体可见的 observable_tell；公开行动用 OVERT_PRESSURE 或 DIRECT_COLLISION。只能引用 legal_entity_ids 已列出的既有实体，可给新线索起唯一 ID。fact_id 只取列表原样，无对应就省略。资源变化只操作自己的已列资源，扣减不得超过余额。要消耗资源可只提交一个 MUTATE_RESOURCE，payload 只写 owner_id、resource_key、delta，不给事件添异地 region。收到拒绝时按字段错误修正，并缩减为一个动作。
