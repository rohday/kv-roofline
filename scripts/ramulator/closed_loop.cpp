// Closed-loop read frontend for Ramulator 2.1 (Phase 3 plan, Section 8, check 5).
//
// Keeps `in_flight` read requests of `request_bytes` bytes outstanding. Each request is split into transactions of
// the memory system's transaction size at consecutive addresses, sent in order as the controllers accept them; a
// request completes when its last transaction returns, and its slot starts the next request at once, until
// `num_requests` requests have completed. Request base addresses are random and aligned to the request size.
//
// Statistics, in steady state with `in_flight` requests outstanding: from the `warmup`-th completion to the issue of
// the last request (after which the requests in flight drain), the completed requests, the cycles, and the summed
// request latency in cycles (issue of the first transaction to the return of the last). Ending the window at the last
// issue rather than the last completion keeps requests that were part-way through at the start of the window from
// being counted without the matching partial requests at its end. To measure M requests, set num_requests to
// warmup + M + in_flight.
//
// scripts/ramulator/setup.sh copies this file into src/ramulator/frontend/impl/closed_loop/, adds it to the build and
// regenerates the Python wrappers (ramulator.frontend.ClosedLoop).

#include <deque>
#include <fmt/format.h>
#include <random>
#include <vector>

#include "ramulator/base/param.h"
#include "ramulator/frontend/i_frontend.h"

namespace Ramulator {

class ClosedLoop : public IFrontEnd, public Implementation {
  // Closed-loop reads: N requests of g bytes in flight.
  RAMULATOR_REGISTER_IMPLEMENTATION(IFrontEnd, ClosedLoop, "ClosedLoop")

 private:
  struct Slot {
    Addr_t base = 0;
    int to_send = 0;      // transactions not yet accepted by the memory system
    int outstanding = 0;  // transactions accepted and not yet returned
    int next = 0;         // index of the next transaction to send
    int64_t issued_at = 0;
  };

  int m_in_flight = 1;
  int m_request_bytes = 64;
  int m_num_requests = 20000;
  int m_warmup = 2000;
  int64_t m_address_space = int64_t(1) << 32;
  uint64_t m_seed = 1;
  int m_max_failures = 64;  // rejected sends after which a cycle stops trying (the controllers' queues are full)

  int m_tx_bytes = 0;
  int m_tx_per_request = 0;
  std::vector<Slot> m_slots;
  std::deque<int> m_ready;  // slots with transactions left to send, in round-robin order
  std::mt19937_64 m_rng;
  int m_started = 0;
  int m_completed = 0;
  int64_t m_measure_start = 0;
  int64_t m_measure_end = -1;  // cycle of the last request's issue: the end of the measurement window

  // Stats
  int64_t s_measured_requests = 0;
  int64_t s_measured_cycles = 0;
  int64_t s_total_latency_cycles = 0;
  int64_t s_tx_bytes = 0;
  float s_tck_ns = 0.0f;  // memory clock period

 public:
  void init() override {
    RAMULATOR_PARSE_PARAM(m_clock_ratio, unsigned int, "clock_ratio").default_val(1);
    RAMULATOR_PARSE_PARAM(m_in_flight, int, "in_flight").required();
    RAMULATOR_PARSE_PARAM(m_request_bytes, int, "request_bytes").required();
    RAMULATOR_PARSE_PARAM(m_num_requests, int, "num_requests").default_val(20000);
    RAMULATOR_PARSE_PARAM(m_warmup, int, "warmup").default_val(2000);
    RAMULATOR_PARSE_PARAM(m_address_space, int64_t, "address_space").default_val(4294967296);  // 4 GiB
    RAMULATOR_PARSE_PARAM(m_seed, uint64_t, "seed").default_val(1);
    RAMULATOR_PARSE_PARAM(m_max_failures, int, "max_failures").default_val(64);
    if (m_in_flight < 1 || m_request_bytes < 1 || m_warmup + m_in_flight >= m_num_requests) {
      throw std::runtime_error("ClosedLoop: in_flight and request_bytes must be positive, warmup + in_flight below num_requests");
    }
    m_rng.seed(m_seed);
    m_slots.resize(m_in_flight);

    m_stats.add("measured_requests", s_measured_requests);
    m_stats.add("measured_cycles", s_measured_cycles);
    m_stats.add("total_latency_cycles", s_total_latency_cycles);
    m_stats.add("tx_bytes", s_tx_bytes);
    m_stats.add("tck_ns", s_tck_ns);
  }

  void tick() override {
    m_clk++;
    if (m_tx_bytes == 0) {  // first cycle: the memory system is connected
      m_tx_bytes = m_memory_system->get_tx_bytes();
      if (m_request_bytes % m_tx_bytes != 0) {
        throw std::runtime_error(fmt::format("ClosedLoop: request_bytes {} is not a multiple of the transaction size {}",
                                             m_request_bytes, m_tx_bytes));
      }
      m_tx_per_request = m_request_bytes / m_tx_bytes;
      s_tx_bytes = m_tx_bytes;
      s_tck_ns = m_memory_system->get_tCK();
      for (int i = 0; i < m_in_flight && m_started < m_num_requests; i++) {
        start(i);
      }
    }
    int failures = 0;
    size_t visits = m_ready.size();
    for (size_t k = 0; k < visits && failures < m_max_failures; k++) {
      int i = m_ready.front();
      m_ready.pop_front();
      Slot& s = m_slots[i];
      while (s.to_send > 0) {
        Addr_t addr = s.base + Addr_t(s.next) * m_tx_bytes;
        Request req(addr, Request::Type::Read, 0, [this, i](Request&) { this->returned(i); });
        req.size_bytes = m_tx_bytes;
        if (!m_memory_system->send(req)) {  // that channel's queue is full: retry next cycle
          failures++;
          break;
        }
        s.to_send--;
        s.outstanding++;
        s.next++;
      }
      if (s.to_send > 0) m_ready.push_back(i);
    }
  }

  bool is_finished() override {
    return m_completed >= m_num_requests;
  }

  void update_stats() override {
    if (m_completed < m_warmup) {
      s_measured_cycles = 0;
    } else {
      s_measured_cycles = (m_measure_end >= 0 ? m_measure_end : m_clk) - m_measure_start;
    }
  }

  void finalize() override {
    update_stats();
  }

 private:
  void start(int i) {
    Slot& s = m_slots[i];
    int64_t n_bases = m_address_space / m_request_bytes;
    s.base = Addr_t((m_rng() % uint64_t(n_bases)) * uint64_t(m_request_bytes));
    s.to_send = m_tx_per_request;
    s.outstanding = 0;
    s.next = 0;
    s.issued_at = m_clk;
    m_started++;
    m_ready.push_back(i);
  }

  void returned(int i) {
    Slot& s = m_slots[i];
    s.outstanding--;
    if (s.outstanding > 0 || s.to_send > 0) return;
    m_completed++;
    if (m_completed == m_warmup) {
      m_measure_start = m_clk;
    } else if (m_completed > m_warmup && m_measure_end < 0) {
      s_measured_requests++;
      s_total_latency_cycles += m_clk - s.issued_at;
    }
    if (m_started < m_num_requests) {
      start(i);
      if (m_started == m_num_requests && m_measure_end < 0) m_measure_end = m_clk;
    }
  }
};

}  // namespace Ramulator
