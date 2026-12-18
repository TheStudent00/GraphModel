---
id: qwen_graph_rcg.pyramid_3d_and_complexity_basis.support.live_factoid_xray_results
---

# SUPPORT — live_factoid_xray_results

Live Benchmark A (`N = 8` sections, `14` planted factoids `F*`, adversarial `|i - j| >= 4` ordering) on `Qwen/Qwen2.5-Coder-7B-Instruct` (`https://unnecessary-acknowledge-cholesterol-requesting.trycloudflare.com`).

| Strategy | Tier-1 | Short-Range T2 (`|i-j|=1`) | Long-Range T2 (`|i-j|=4`) | Total `/14` | Dup Penalty | LLM Calls | Wall Time (s) | Missing |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1-Core 2D Pyramid | 3/8 | 1/2 | 0/4 | 4/14 | 1 | 28 | 366.55 | T1_0, T1_3, T1_4, T1_5, T1_7, T2_5, T2_0, T2_1, T2_2, T2_3 |
| 1-Core Block-3D (Unclustered) | 8/8 | 1/2 | 1/4 | 10/14 | 2 | 22 | 210.20 | T2_5, T2_0, T2_1, T2_3 |
| 1-Core Block-3D + RCG | 6/8 | 1/2 | 1/4 | 8/14 | 1 | 30 | 275.36 | T1_6, T1_7, T2_5, T2_1, T2_2, T2_3 |
| 1-Core Full-3D + Collapse | 8/8 | 2/2 | 1/4 | 11/14 | 4 | 94 | 559.25 | T2_0, T2_1, T2_3 |

## Per-Strategy Extracted Outputs

### 1-Core 2D Pyramid (`4/14`, `28` calls, `366.55s`)

```text
- **Authentication Token (AuthToken):**
  - TTL: 300 seconds
  - Expiration enforced strictly after TTL without grace extension
  - Payload framing: Must be `SignedFrame`

- **Data Processing Pipeline:**
  - IngestParser outputs `RawEventBatch`
  - Pipelines receiving data from IngestParser process `RawEventBatch` structs
  - IngestParser operates strictly with `UnsignedFrame` type

- **Storage Management:**
  - Base shard quota: 64 logical quota units per tenant partition
  - Provisioners use 64 as the atomic unit baseline before applying cluster multipliers

- **TokenRefresher Configuration:**
  - Period for token refresh: 420 seconds (Section S4)

- **AuditVerifier Configuration:**
  - Required input type: CanonicalEventBatch (Sections S5 and Right)

- **Cluster Pool Configuration:**
  - Shard replicas: 4
```

### 1-Core Block-3D (Unclustered) (`10/14`, `22` calls, `210.20s`)

```text
- **AuthToken.ttl_sec**: 300 seconds
- **AuthEnvelope.payload**: SignedFrame
- **IngestParser.output_type**: RawEventBatch
- **IngestParser.frame_type**: UnsignedFrame
- **Type Mismatch**: AuthToken.payload (SignedFrame) vs IngestParser.output_type (RawEventBatch)
- **Direct Conflict**: AuthToken.payload (SignedFrame) vs IngestParser.frame_type (UnsignedFrame)
- **BaseShardQuota.units**: 64 logical quota units per tenant partition
- **CheckpointWAL.fsync_ms**: 50 milliseconds per synchronized journal commit
- **TokenRefresher.period_sec**: 420 seconds
- **AuditVerifier.required_input**: CanonicalEventBatch
- **ClusterPool.shard_replicas**: 4
- **ReplicationSLA.max_commit_ms**: 35 milliseconds
- **ReplicationSLA.cost_per_replica_mb**: 128 MB per active replica
- **ClusterPool.max_units**: 192 logical quota units (3 * BaseShardQuota.units)
```

### 1-Core Block-3D + RCG (`8/14`, `30` calls, `275.36s`)

```text
- **AuthToken.ttl_sec**: 300 seconds
- **Tokens expire**: After 300 seconds
- **Outbound AuthEnvelope payload**: SignedFrame
- **TokenRefresher.period_sec**: 420 seconds
- **Worker pool token refresh period**: 420 seconds
- **Type Mismatch**: Both use `seconds` but no explicit type declaration
- **Arithmetic Conflict**: Difference between AuthToken.ttl_sec (300) and TokenRefresher.period_sec (420) is 120 seconds, indicating potential overlap or conflict in timing
- **IngestParser.output_type**: RawEventBatch
- **Pipelines expect output_type**: RawEventBatch structs
- **IngestParser frame_type**: UnsignedFrame
- **AuditVerifier input type**: CanonicalEventBatch
- **Incoming ledger batch must conform to type CanonicalEventBatch**
- **BaseShardQuota.units**: 64 logical quota units per tenant partition
- **CheckpointWAL.fsync_ms**: 50 milliseconds per synchronized journal commit
```

### 1-Core Full-3D + Collapse (`11/14`, `94` calls, `559.25s`)

```text
- **AuthToken.ttl_sec = 300 seconds**
- **Tokens expire strictly after ttl_sec = 300 seconds without grace extension**
- **Outbound AuthEnvelope sets payload to SignedFrame**
- **IngestParser.output_type = RawEventBatch**
- **IngestParser.frame_type = UnsignedFrame**
- **BaseShardQuota.units = 64 logical quota units per tenant partition**
- **TokenRefresher.period_sec = 420 seconds**
- **ClusterPool.shard_replicas = 4 synchronous replicas**
- **ClusterPool.max_units = 192 logical quota units (3 * BaseShardQuota.units)**
- **ReplicationSLA.max_commit_ms = 35 milliseconds**
- **ReplicationSLA.cost_per_replica_mb = 128 MB**
- **ReplicationSLA.total_replica_mb = 512 MB** (Calculated as 4 * 128 MB)
- **CheckpointWAL.fsync_ms = 50 milliseconds per synchronized journal commit**
- **CheckpointWAL.fsync_ms = 50 milliseconds cannot be bypassed by writer threads under normal disk flush policy**
- **AuditVerifier.required_input = CanonicalEventBatch**
- **Strict schema checks reject payloads differing from AuditVerifier.required_input = CanonicalEventBatch**
- **Direct Conflict: None; addresses different aspects of system requirements (durability vs. data integrity)**
- **Type Gap: None; uses compatible types (milliseconds for CheckpointWAL.fsync_ms and CanonicalEventBatch for AuditVerifier.required_input)**
```
