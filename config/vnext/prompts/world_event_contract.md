WorldEvent 每项键：event_id（卷内唯一）、chapter_no、seq_in_chapter（章内唯一非负整数）、origin、op、payload。选填 scene_no、actor_id、region、entity_refs、preconditions、observable_tell。origin 只用 ON_SCREEN / OFF_SCREEN_DAEMON / BACK_PATCH。
- MOVE_ACTOR：location，角色 ID 放顶层 actor_id 或 payload.actor_id，选填 region。跨区前先推进时间。
- TRANSFER_PROP：prop_id，from_holder_id/from_location 二选一，to_holder_id/to_location 二选一。双方同地。
- MUTATE_RESOURCE：owner_id、resource_key、delta（正收负支）。
- SET_BELIEF：holder_id、已登记 fact_id、stance（TRUE_KNOWN/MISLED/SUSPECTED/IGNORANT），选填 confidence。TRUE_KNOWN 可省略或简写 believed_content，引擎按 fact_id 绑定权威文本；MISLED/SUSPECTED 必须填写非空的 believed_content。
- CHANGE_RELATION：source_id、target_id、stance。
- ADVANCE_CLOCK：elapsed_days_delta（正整数），选填 current_date。
- PLANT_LATENT_CLUE：clue_id、surface_desc，选填 location、holder_id、fact_id。
- PLANT_LATENT_PROP：prop_id、name，holder_id/location 二选一，选填 condition，仅 BACK_PATCH。
- ACTOR_STATUS：status（ALIVE/INJURED/CAPTURED/DEAD），角色 ID 放顶层 actor_id 或 payload.actor_id。
- RESOLVE_TRUTH：truth_id，选填 clue_id。
前置断言形如 prop:P.holder==A、actor:A.status==ALIVE、fact:F.known_by:A、resource:A.salt>=1。离屏事件填写可见物理痕迹。
