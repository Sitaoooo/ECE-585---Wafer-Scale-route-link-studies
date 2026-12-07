#pragma once
#include "systemc.h"
#include <array>
#include <deque>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "common/msg.h"

constexpr int KV_TAG_BASE = 0x8000;
inline bool IsKvTag(int tag) { return tag >= KV_TAG_BASE && tag < 0xFFFF; }
class config_helper_pds;
extern config_helper_pds *g_kv_host;
void KvHbmFetch(int cid, long need_ns);
sc_time KvHbmBusy(int cid);
void KvHbmWrite(int cid, long ns);
void KvPartLanded(int req);

enum StatPort { SP_W, SP_E, SP_N, SP_S, SP_CORE, SP_HOST,
                SP_W_IN, SP_E_IN, SP_N_IN, SP_S_IN, SP_CORE_IN, SP_HOST_IN, SP_NUM };
enum StatNet { SN_DATA, SN_CTRL };
enum StatBlock { SB_NEXT_FULL, SB_CORE_BUSY, SB_LOCKED, SB_OUT_FULL, SB_NUM };
enum StatQueue { SQ_DIN = 0, SQ_DOUT = 5, SQ_CIN = 10, SQ_COUT = 15,
                 SQ_HOST_IN = 20, SQ_HOST_OUT = 21, SQ_HOST_COUT = 22, SQ_NUM = 23 };
enum StatReq { RQ_PIPE, RQ_PREFILL_START, RQ_ADMIT };

class RouterUnit;
class Stats {
public:
    explicit Stats(int grid_size);
    void router_step(RouterUnit *r);
    void block(int rid, int q, int cause);
    void route_block(int rid, int q, bool locked, bool full);
    void link(int rid, int port, int net, const Msg &m);
    void xfer_req(int src, int dst, int tag);
    void xfer_ack(int src);
    void xfer_sent(int src, bool first, bool last, int packets);
    void xfer_recv(int src, int dst, int tag);
    void xfer_hbm(int src, int dst, int tag);
    void core_prim(int cid, bool send, int type, sc_time dt);
    void dma_job(int cid, sc_time dt);
    void kv_write(int cid, long ns);
    void kv_wait(int cid, sc_time dt);
    void req(int id, int what, long long value);
    void group_size(int n) { tp_ = n; }
    void trace_prim(int cid, bool send, int type, int tag, int peer, sc_time t0);
    void trace_barrier(int job);
    void dump(const std::string &dir);

private:
    int tp_ = 1;
    void note(int rid, int q, int cause);
    int row_of(const Msg &m) const;
    std::string trace_dir_;
    FILE *prims_ = nullptr, *bars_ = nullptr;
    std::vector<std::array<std::array<int, 10>, SQ_NUM>> who_;
    std::map<std::array<int, 13>, std::array<long long, 3>> waits_;
    bool same_group(int a, int b) const { return tp_ > 1 && a / tp_ == b / tp_; }
    struct RouterRec {
        RouterUnit *r = nullptr;
        long long last = 0;
        long long area[SQ_NUM] = {};
        int max[SQ_NUM] = {};
        int cause[SQ_NUM];
        long long blocked[SQ_NUM][SB_NUM] = {};
    };
    struct LinkRec { long long messages = 0, packets = 0, bytes = 0, busy = 0; };
    struct Xfer {
        int src, dst, tag;
        long long packets = 0, bytes = 0;
        long long t[6] = {-1, -1, -1, -1, -1, -1};
    };
    int n_;
    std::vector<RouterRec> routers_;
    std::vector<LinkRec> links_;
    std::vector<Xfer> xfers_;
    std::map<std::tuple<int, int, int>, std::deque<int>> open_;
    std::vector<int> cur_;
    std::vector<std::array<long long, 8>> cores_;
    std::map<int, std::array<long long, 3>> reqs_;
};
extern Stats *g_stats;
