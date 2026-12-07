#include "utils/ece585.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

#include "defs/spec.h"
#include "router/router.h"
#include "monitor/config_helper_pds.h"

Stats *g_stats = nullptr;

namespace {
const int KINDS = MSG_TYPE_NUM + 2;
const char *KIND_NAME[KINDS] = {"CONFIG", "DATA_ACT", "REQUEST", "ACK", "DONE", "S_DATA", "P_DATA", "DATA_KV",
                                "DATA_COLL"};
const char *PORT_NAME[SP_NUM] = {"W", "E", "N", "S", "CORE", "HOST",
                                 "W_IN", "E_IN", "N_IN", "S_IN", "CORE_IN", "HOST_IN"};
const char *DIR_NAME[5] = {"W", "E", "N", "S", "CORE"};
enum { C_ACK_WAIT, C_RECV_DATA, C_RECV_START, C_SEND_DATA, C_DMA, C_KV_WRITE, C_KV_CHARGED, C_KV_WAIT };
enum { T_REQ, T_ACK, T_FIRST, T_LAST, T_RECV, T_HBM };

long long now_ps() { return (long long)sc_time_stamp().value(); }

const std::queue<sc_bv<256>> *queue_of(const RouterUnit *r, int q) {
    if (q < SQ_DOUT) return &r->buffer_i[q - SQ_DIN];
    if (q < SQ_CIN) return &r->buffer_o[q - SQ_DOUT];
    if (q < SQ_COUT) return &r->ctrl_buffer_i[q - SQ_CIN];
    if (q < SQ_HOST_IN) return &r->ctrl_buffer_o[q - SQ_COUT];
    return q == SQ_HOST_IN ? r->host_buffer_i : q == SQ_HOST_OUT ? r->host_buffer_o : r->host_ctrl_buffer_o;
}
int queue_size(const RouterUnit *r, int q) {
    const std::queue<sc_bv<256>> *b = r ? queue_of(r, q) : nullptr;
    return b ? (int)b->size() : 0;
}
std::string queue_name(int q) {
    if (q >= SQ_HOST_IN) return q == SQ_HOST_IN ? "host_in" : q == SQ_HOST_OUT ? "host_out" : "host_cout";
    const char *group[4] = {"din_", "dout_", "cin_", "cout_"};
    return std::string(group[q / 5]) + DIR_NAME[q % 5];
}
std::string ns(long long ps) {
    if (ps < 0) return "";
    char b[32];
    snprintf(b, sizeof b, "%lld.%03lld", ps / 1000, ps % 1000);
    return b;
}
}

Stats::Stats(int grid_size)
    : n_(grid_size), routers_(grid_size), links_((size_t)grid_size * SP_NUM * 2 * KINDS),
      cur_(grid_size, -1), cores_(grid_size) {
    for (auto &R : routers_) std::fill(R.cause, R.cause + SQ_NUM, -1);
    for (auto &c : cores_) c.fill(0);
    if (const char *d = getenv("WAFERAI_TRACE_DIR")) {
        trace_dir_ = d;
        std::error_code ec;
        std::filesystem::create_directories(trace_dir_, ec);
        prims_ = fopen((trace_dir_ + "/prims.csv").c_str(), "w");
        bars_ = fopen((trace_dir_ + "/barriers.csv").c_str(), "w");
        if (prims_) fprintf(prims_, "core,dir,type,tag,peer,start_ns,end_ns\n");
        if (bars_) fprintf(bars_, "group,time_ns\n");
        who_.resize(grid_size);
    }
}

void Stats::router_step(RouterUnit *r) {
    RouterRec &R = routers_[r->rid];
    R.r = r;
    long long now = now_ps(), dt = now - R.last;
    for (int q = 0; q < SQ_NUM; q++) {
        int n = queue_size(r, q);
        R.area[q] += n * dt;
        R.max[q] = std::max(R.max[q], n);
        if (R.cause[q] >= 0) R.blocked[q][R.cause[q]] += dt;
        if (R.cause[q] >= 0 && dt > 0 && !trace_dir_.empty()) {
            std::array<int, 13> k;
            k[0] = r->rid, k[1] = q, k[2] = R.cause[q];
            std::copy(who_[r->rid][q].begin(), who_[r->rid][q].end(), k.begin() + 3);
            auto &v = waits_[k];
            if (!v[0]) v[1] = R.last;
            v[0] += dt, v[2] = now;
        }
        R.cause[q] = -1;
    }
    R.last = now;
}

void Stats::block(int rid, int q, int cause) {
    routers_[rid].cause[q] = cause;
    if (!trace_dir_.empty()) note(rid, q, cause);
}

int Stats::row_of(const Msg &m) const {
    if (m.msg_type_ != DATA) return -1;
    auto it = open_.find({m.source_, m.des_, m.tag_id_});
    return it == open_.end() || it->second.empty() ? -1 : it->second.front();
}

void Stats::note(int rid, int q, int cause) {
    auto &w = who_[rid][q];
    w.fill(-1);
    const RouterUnit *r = routers_[rid].r;
    const std::queue<sc_bv<256>> *b = r ? queue_of(r, q) : nullptr;
    if (!b || b->empty()) return;
    Msg m = DeserializeMsg(b->front());
    w[0] = m.msg_type_, w[1] = m.source_, w[2] = m.des_, w[3] = m.tag_id_, w[4] = row_of(m);
    bool ctrl = q >= SQ_CIN && q < SQ_HOST_IN;
    const std::queue<sc_bv<256>> *a = nullptr;
    if (cause == SB_LOCKED) {
        w[5] = DATA, w[8] = r->output_lock[GetNextHop(m.des_, rid)];
        return;
    }
    if (cause == SB_NEXT_FULL && q < SQ_HOST_IN && q % 5 < 4) {
        Directions dir = (Directions)(q % 5);
        const RouterUnit *n = routers_[GetInputSource(dir, rid)].r;
        int back = GetOpposeDirection(dir);
        if (n) a = ctrl ? &n->ctrl_buffer_i[back] : &n->buffer_i[back];
    } else if (cause == SB_OUT_FULL) {
        int out = GetNextHop(m.des_, rid);
        if (ctrl) a = out == HOST ? r->host_ctrl_buffer_o : &r->ctrl_buffer_o[out];
        else a = out == HOST ? r->host_buffer_o : &r->buffer_o[out];
    }
    if (a && !a->empty()) {
        Msg x = DeserializeMsg(a->front());
        w[5] = x.msg_type_, w[6] = x.source_, w[7] = x.des_, w[8] = x.tag_id_, w[9] = row_of(x);
    }
}

void Stats::trace_prim(int cid, bool send, int type, int tag, int peer, sc_time t0) {
    if (prims_)
        fprintf(prims_, "%d,%c,%d,%d,%d,%s,%s\n", cid, send ? 'S' : 'R', type, tag, peer,
                ns((long long)t0.value()).c_str(), ns(now_ps()).c_str());
}

void Stats::trace_barrier(int job) {
    if (bars_) fprintf(bars_, "%c,%s\n", job ? 'D' : 'P', ns(now_ps()).c_str());
}

void Stats::route_block(int rid, int q, bool locked, bool full) {
    if (locked) block(rid, q, SB_LOCKED);
    else if (full) block(rid, q, SB_OUT_FULL);
}

void Stats::link(int rid, int port, int net, const Msg &m) {
    int k = m.msg_type_ == DATA && IsKvTag(m.tag_id_) ? MSG_TYPE_NUM
          : m.msg_type_ == DATA && same_group(m.source_, m.des_) ? MSG_TYPE_NUM + 1
          : (int)m.msg_type_;
    if (k < 0 || k >= KINDS) return;
    LinkRec &L = links_[(((size_t)rid * SP_NUM + port) * 2 + net) * KINDS + k];
    long long p = m.roofline_packets_;
    bool no_data = net == SN_CTRL || (m.msg_type_ == S_DATA && m.is_end_);
    L.messages++;
    L.packets += p;
    L.bytes += no_data ? 0 : m.msg_type_ == CONFIG ? 16 : p * HW_NOC_PAYLOAD_PER_CYCLE * 16;
    L.busy += p * CYCLE * 1000;
}

void Stats::xfer_req(int src, int dst, int tag) {
    Xfer x;
    x.src = src, x.dst = dst, x.tag = tag;
    x.t[T_REQ] = now_ps();
    cur_[src] = (int)xfers_.size();
    open_[{src, dst, tag}].push_back(cur_[src]);
    xfers_.push_back(x);
}

void Stats::xfer_ack(int src) {
    if (cur_[src] >= 0) xfers_[cur_[src]].t[T_ACK] = now_ps();
}

void Stats::xfer_sent(int src, bool first, bool last, int packets) {
    if (cur_[src] < 0) return;
    Xfer &x = xfers_[cur_[src]];
    if (first) {
        x.t[T_FIRST] = now_ps();
        x.packets = packets;
        x.bytes = (long long)packets * HW_NOC_PAYLOAD_PER_CYCLE * 16;
    }
    if (last) x.t[T_LAST] = now_ps();
}

void Stats::xfer_recv(int src, int dst, int tag) {
    auto it = open_.find({src, dst, tag});
    if (it == open_.end() || it->second.empty()) return;
    xfers_[it->second.front()].t[T_RECV] = now_ps();
    if (!IsKvTag(tag)) it->second.pop_front();
}

void Stats::xfer_hbm(int src, int dst, int tag) {
    auto it = open_.find({src, dst, tag});
    if (it == open_.end() || it->second.empty()) return;
    xfers_[it->second.front()].t[T_HBM] = now_ps();
    it->second.pop_front();
}

void Stats::core_prim(int cid, bool send, int type, sc_time dt) {
    int c = send ? (type == SEND_DATA ? C_SEND_DATA : -1)
                 : type == RECV_ACK ? C_ACK_WAIT
                 : type == RECV_DATA ? C_RECV_DATA
                 : type == RECV_START ? C_RECV_START : -1;
    if (c >= 0) cores_[cid][c] += (long long)dt.value();
}

void Stats::dma_job(int cid, sc_time dt) { cores_[cid][C_DMA] += (long long)dt.value(); }
void Stats::kv_write(int cid, long ns) { cores_[cid][C_KV_WRITE] += ns * 1000LL; }
void Stats::kv_wait(int cid, sc_time dt) { cores_[cid][C_KV_WAIT] += (long long)dt.value(); }

void Stats::req(int id, int what, long long value) {
    auto &r = reqs_.emplace(id, std::array<long long, 3>{-1, -1, -1}).first->second;
    if (r[what] < 0) r[what] = value;
}

void Stats::dump(const std::string &dir) {
    long long end = now_ps();
    for (auto &R : routers_)
        if (R.r) router_step(R.r);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    auto create = [&](const char *name, const char *header) {
        std::string path = dir + "/" + name;
        FILE *f = fopen(path.c_str(), "w");
        if (!f) fprintf(stderr, "--stats-dir: cannot write %s\n", path.c_str());
        else fprintf(f, "%s\n", header);
        return f;
    };

    if (FILE *f = create("links.csv", "router,port,net,kind,messages,packets,bytes,busy_ns")) {
        for (size_t i = 0; i < links_.size(); i++) {
            const LinkRec &L = links_[i];
            if (!L.messages) continue;
            int k = i % KINDS, net = i / KINDS % 2, port = i / KINDS / 2 % SP_NUM, rid = i / KINDS / 2 / SP_NUM;
            fprintf(f, "%d,%s,%s,%s,%lld,%lld,%lld,%s\n", rid, PORT_NAME[port], net ? "ctrl" : "data",
                    KIND_NAME[k], L.messages, L.packets, L.bytes, ns(L.busy).c_str());
        }
        fclose(f);
    }

    if (FILE *f = create("queues.csv",
                       "router,queue,avg,msg_ns,max,final,next_full_ns,core_busy_ns,locked_ns,out_full_ns")) {
        for (int rid = 0; rid < n_; rid++) {
            const RouterRec &R = routers_[rid];
            for (int q = 0; q < SQ_NUM; q++) {
                const long long *b = R.blocked[q];
                int final_size = queue_size(R.r, q);
                if (!R.area[q] && !R.max[q] && !final_size && !b[0] && !b[1] && !b[2] && !b[3]) continue;
                fprintf(f, "%d,%s,%.6f,%s,%d,%d,%s,%s,%s,%s\n", rid, queue_name(q).c_str(),
                        end > 0 ? (double)R.area[q] / end : 0.0, ns(R.area[q]).c_str(), R.max[q], final_size,
                        ns(b[SB_NEXT_FULL]).c_str(), ns(b[SB_CORE_BUSY]).c_str(), ns(b[SB_LOCKED]).c_str(),
                        ns(b[SB_OUT_FULL]).c_str());
            }
        }
        fclose(f);
    }

    if (FILE *f = create("cores.csv", "core,ack_wait_ns,recv_data_ns,recv_start_ns,send_data_ns,"
                                    "dma_busy_ns,kv_hbm_write_ns,kv_hbm_charged_ns,kv_hbm_wait_ns")) {
        for (int c = 0; c < n_; c++) {
            const auto &t = cores_[c];
            if (std::all_of(t.begin(), t.end(), [](long long v) { return v == 0; })) continue;
            fprintf(f, "%d", c);
            for (long long v : t) fprintf(f, ",%s", ns(v).c_str());
            fprintf(f, "\n");
        }
        fclose(f);
    }

    if (FILE *f = create("transfers.csv", "id,kind,src,dst,tag,req,packets,bytes,req_ns,ack_ns,"
                                        "first_sent_ns,last_sent_ns,last_recv_ns,hbm_done_ns")) {
        for (size_t i = 0; i < xfers_.size(); i++) {
            const Xfer &x = xfers_[i];
            bool kv = IsKvTag(x.tag);
            const char *kind = kv ? "kv" : same_group(x.src, x.dst) ? "collective" : "activation";
            fprintf(f, "%zu,%s,%d,%d,%d,%s,%lld,%lld", i, kind, x.src, x.dst, x.tag,
                    kv ? std::to_string(x.tag - KV_TAG_BASE).c_str() : "", x.packets, x.bytes);
            for (long long t : x.t) fprintf(f, ",%s", ns(t).c_str());
            fprintf(f, "\n");
        }
        fclose(f);
    }

    if (!trace_dir_.empty()) {
        if (prims_) fclose(prims_);
        if (bars_) fclose(bars_);
        prims_ = bars_ = nullptr;
        const char *cause[SB_NUM] = {"next_full", "core_busy", "locked", "out_full"};
        if (FILE *f = fopen((trace_dir_ + "/waits.csv").c_str(), "w")) {
            fprintf(f, "router,queue,cause,type,src,dst,tag,row,b_type,b_src,b_dst,b_tag,b_row,wait_ns,first_ns,"
                       "last_ns\n");
            for (const auto &e : waits_) {
                const auto &k = e.first;
                fprintf(f, "%d,%s,%s", k[0], queue_name(k[1]).c_str(), cause[k[2]]);
                for (int i = 3; i < 13; i++) fprintf(f, ",%d", k[i]);
                fprintf(f, ",%s,%s,%s\n", ns(e.second[0]).c_str(), ns(e.second[1]).c_str(),
                        ns(e.second[2]).c_str());
            }
            fclose(f);
        }
    }

    if (FILE *f = create("requests.csv", "req,decode_pipe,prefill_start_ns,decode_admit_ns")) {
        for (const auto &e : reqs_) {
            const auto &r = e.second;
            fprintf(f, "%d,%s,%s,%s\n", e.first, r[RQ_PIPE] < 0 ? "" : std::to_string(r[RQ_PIPE]).c_str(),
                    ns(r[RQ_PREFILL_START]).c_str(), ns(r[RQ_ADMIT]).c_str());
        }
        fclose(f);
    }
}

config_helper_pds *g_kv_host = nullptr;

void KvPartLanded(int req) { g_kv_host->kv_part_landed(req); }

static std::vector<long long> hbm_busy_until_;
void KvHbmFetch(int cid, long need) {
    if ((int)hbm_busy_until_.size() <= cid) hbm_busy_until_.resize(cid + 1, 0);
    hbm_busy_until_[cid] = std::max(hbm_busy_until_[cid], now_ps() + need * 1000LL);
}
sc_time KvHbmBusy(int cid) {
    long long left = cid < (int)hbm_busy_until_.size() ? hbm_busy_until_[cid] - now_ps() : 0;
    return left > 0 ? sc_time((double)left, SC_PS) : SC_ZERO_TIME;
}
void KvHbmWrite(int cid, long dt) {
    if (g_stats) g_stats->kv_write(cid, dt);
}
