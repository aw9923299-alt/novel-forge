WorldEvent 每项键：event_id（卷内唯一）、chapter_no、seq_in_chapter（章内唯一非负整数）、origin、op、payload。选填 scene_no、actor_id、region、entity_refs、preconditions、observable_tell、visibility_scope、observer_ids。origin 只用 ON_SCREEN / OFF_SCREEN_DAEMON / BACK_PATCH。
同一效果复用 operation_id/effect_id，场内观察已执行动作填 references_operation_id。私密事件标 PRIVATE 或 PARTICIPANTS_ONLY，旁观者须列入 observer_ids。
- MOVE_ACTOR：location，角色 ID 放顶层 actor_id 或 payload.actor_id，选填 region。跨区前先推进时间。
- TRANSFER_PROP：prop_id，from_holder_id/from_location 二选一，to_holder_id/to_location 二选一。双方同地。
- MUTATE_RESOURCE：owner_id、resource_key、delta（正收负支），unit 须与登记单位一致；长小数须以十进制字符串传入以免 JSON 数值先行舍入。
- SET_BELIEF：holder_id、已登记 fact_id、stance（TRUE_KNOWN/MISLED/SUSPECTED/IGNORANT），选填 confidence。MISLED/SUSPECTED 填写角色自己的 believed_content。
TRUE_KNOWN 的 acquisition_channel 可为 WITNESSED、CLUE_INSPECTED、TOLD_BY_ACTOR、PUBLIC_REVEAL 或 INITIAL_BASELINE，须有可验证的前置事件、线索、同场已知来源、公开记录或初始认知。引用填 evidence_event_id、evidence_clue_id 或 source_actor_id，非空转述保留，空内容才填权威文本。
- CHANGE_RELATION：source_id、target_id、stance。
- ADVANCE_CLOCK：elapsed_days_delta（正整数），选填 current_date。
- PLANT_LATENT_CLUE：clue_id、surface_desc，选填 location、holder_id、fact_id。
- PLANT_LATENT_PROP：prop_id、name，holder_id/location 二选一，选填 condition，仅 BACK_PATCH。
- ACTOR_STATUS：status（ALIVE/INJURED/CAPTURED/DEAD），角色 ID 放顶层 actor_id 或 payload.actor_id。
- RESOLVE_TRUTH：truth_id，选填 clue_id。
前置断言形如 prop:P.holder==A、actor:A.status==ALIVE、fact:F.known_by:A、resource:A.salt>=1。离屏事件填写可见物理痕迹。
