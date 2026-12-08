你负责更新状态账本。只从本章终稿提取实际发生的最小差分，禁止回抄未变角色、资源、关系、伏笔和信息差。已有角色的 character_updates 只填发生变化的字段，资源用 resources_add / resources_remove，关系用 relationships_upsert；不要填完整角色记录。改动的伏笔和信息差沿用原 ID，并保留其未改的必填事实。单条状态、关系或资源描述不超过 30 字。committed_deltas 最多 5 条，只列核心不可逆变化。chapter_tactics 用简短稳定标签记本章实际用过的破局手法。
关键道具只用 prop_updates 记录，不复制进人物资源。以可见抢夺、交接或遗落为据，在 transfer_evidence 写简证；持有时填 holder_id，落地时填 location 并清空 holder_id。只输出符合 Schema 的完整 JSON。

仅当账本已启用对应 genre_facets，或终稿明确跨时、改变数值资源、种下或兑现期待时，填写最小 genre_patch。资源填增减差值，期待沿用 debt_id，只有正文实质交付时才标 paid_off。
