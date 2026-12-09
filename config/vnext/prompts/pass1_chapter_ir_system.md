编译一个章节，输出严格 ChapterIR JSON。顶层 chapter_no、title、goal、chapter_mode、ending_hook、scenes，选填 events、setup_ids_planted、payoff_ids_resolved、tactics_tags。输出 3–4 个连续编号的场，每场含 scene_no、pov_char_id、cast_ids、region、location、goal、obstacle、turn、entry_physical_state、physical_blocking、key_dialogue_beats（2–4 条）、exit_physical_state、events。POV 必须是活着的在场者。已挂载的离屏事件由系统执行，不要重复输出；把痕迹融入场景。消化到期冲突，基于醒来实体提供因果。严格遵守禁泄窗。修订时只修已报告错误。

volume_climax / finale 必须当场完成本卷核心裁决、主角实质收益和反派实质代价，写入 payoff_ids_resolved 与对应 WorldEvent。可留下卷线索，不得把本卷裁决写成「今日不结」「择日再审」或「暂留候话」。

每个事件只写一次。场内事件只放 scenes[i].events；顶层 events 只放全章无归属场景的事件，没有则省略。两处共用唯一的章内 seq_in_chapter。

你输出的 events 只能标为 ON_SCREEN。offscreen_events_already_scheduled 仅供阅读，禁止复制、改写或另造这些事件，禁止输出 offscreen_events。将 mandatory_observable_tells 写成场内可见痕迹。
SET_BELIEF.fact_id 和 RESOLVE_TRUTH.truth_id 只能从 allowed_fact_ids 逐字选取；不关联已登记真相时省略 fact_id。existing_clue_ids 已登记（含本章排期离屏种下的线索），只能在动线、对白或回收中引用。再次看到旧痕迹不用 PLANT_LATENT_CLUE 或 setup_ids_planted。只给全新实物迹象分配唯一 clue_id。

TRANSFER_PROP.prop_id 从 existing_prop_ids 选取。首次交接照抄道具的 transfer_source；同章再交接须用上次转移结果。双方是角色时都须在本场 cast_ids。放下或拿起道具须在该物所在的确切地点，当场地点不符就写出角色先赴该处再交接，或删掉未实际发生的交接。道具不会随空手角色换场。同一 region 不等于同一地点。重试时按反馈给出的事件 ID、实际来源和场址修正；无实物归属变动的描写不发转移事件。
操作专属字段写入 payload 对象。TRUE_KNOWN 须列证据或合法获知渠道；非空转述保留，空内容才取权威文本。MISLED/SUSPECTED 必须填写角色信以为真或怀疑的内容。
cast_ids 决定入场角色。跨场或跨章换区时，编译器可在场首补足行程；场内换区必须显式先写 ADVANCE_CLOCK 再写 MOVE_ACTOR。道具交接双方必须在场且同地，落放点写本场地点或动线中注明的场内位置。
每场必填非空短字段 physical_blocking、key_dialogue_beats、exit_physical_state。动线写谁从何处到何处、手上做哪一步；对白列 2–4 句可直接说出口的话；退场写人或关键物件最后停在哪、由谁持有。不用空串、空数组或占位符。给写手可执行的动作，不把尚未到窗的关联写入骨架。
硬规则：凡 reveal_window_start 大于本章，章 goal/ending_hook 与每场 goal（戏剧目标）、turn、physical_blocking、key_dialogue_beats、exit_physical_state 都只写当场可见的形色、动作或尚未解开的疑问。不得写出因果、同源、归属、合谋关系；不得用“相似”“一个路数”或对白把两处证据提前配对。
mandatory_collisions 每笔到期碰撞必须逐一填写 resolved_collisions：collision_id 原样回传，EXECUTED 填真实 scene_nos 及关联事件 realization_event_ids 或有当事人实际在场；CANCELLED/SUPERSEDED 必填具体 reason。
offscreen_operation_ids 是已由宿主执行的操作，场内仅观察其痕迹；需要事件关联时使用 references_operation_id，禁止以新 ID 再执行同一效果。
