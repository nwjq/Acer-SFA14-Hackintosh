/*
 * locationd 崩溃的重现：dispatch_sync 的等待者被内核提前放行。
 *
 *   clang -O1 -arch arm64 -o repro repro.c
 *   ./repro            三项检查，约 15 秒；0 = 通过，1 = 内核有问题
 *   ./repro --emulate  只在好的内核上用：手工发一次旧内核的效果（不带 0x200 的同一事件），
 *                      应当报“提前放行”，用来证明第 2 项能抓到问题
 *
 * 队列结构同 locationd：内层串行队列 A 的目标是底层串行队列 Q（Cohort:0）。
 * 线程 T 已无竞争地拿到 A，正在等 Q；线程 W 再 dispatch_sync(A)。27.x 的 libdispatch 此时
 * 以 T 的端口名为 ident 发 NOTE_WL_SYNC_WAKE|DISCOVER_OWNER|IGNORE_ESTALE|0x200（0x388）。
 * 不认识 0x200 的内核把它当成真的唤醒，T 没轮到就返回。
 */
#include <dispatch/dispatch.h>
#include <errno.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/event.h>
#include <time.h>
#include <unistd.h>

#ifndef EVFILT_WORKLOOP
#define EVFILT_WORKLOOP (-17)
struct kevent_qos_s {
	uint64_t ident;
	int16_t  filter;
	uint16_t flags;
	int32_t  qos;
	uint64_t udata;
	uint32_t fflags;
	uint32_t xflags;
	int64_t  data;
	uint64_t ext[4];
};
#endif
int kevent_id(uint64_t id, const struct kevent_qos_s *chg, int nchg, struct kevent_qos_s *evl,
    int nev, void *data_out, size_t *data_avail, unsigned int flags);

#define WL_FLAGS  (0x1 | 0x2 | 0x400) /* IMMEDIATE | ERROR_EVENTS | WORKLOOP */
#define WL_WAKE   0x008
#define WL_END    0x020
#define WL_HINT   0x388 /* WAKE | DISCOVER_OWNER | IGNORE_ESTALE | 0x200 */

static int
wl(uint64_t id, uint64_t ident, uint16_t flags, uint32_t fflags, uint64_t *addr)
{
	struct kevent_qos_s ke = {
		.ident = ident, .filter = EVFILT_WORKLOOP, .flags = flags, .udata = id, .fflags = fflags,
	};
	if (addr) {
		ke.ext[1] = (uint64_t)addr;  /* EV_EXTIDX_WL_ADDR */
		ke.ext[2] = 0xfffffffe;      /* EV_EXTIDX_WL_MASK */
		ke.ext[3] = *addr;           /* EV_EXTIDX_WL_VALUE */
	}
	int n = kevent_id(id, &ke, 1, &ke, 1, NULL, NULL, WL_FLAGS);
	return n < 0 ? -errno : n ? (int)ke.data : 0;
}

/* 1：0x200 的事件不应当留下 knote */
static int
check_raw(void)
{
	static uint64_t word[16];
	uint64_t me = pthread_mach_thread_np(pthread_self());
	word[0] = me;
	int a = wl((uint64_t)word, me, EV_ADD | EV_DISABLE, WL_HINT, word);
	int d = wl((uint64_t)word, me, EV_DELETE, WL_WAKE | WL_END, NULL);
	int ok = a == 0 && d == ENOENT;
	printf("1 内核接口: 提示事件返回 %d，随后删除返回 %d（应为 0 和 %d）: %s\n", a, d, ENOENT,
	    ok ? "通过" : a == 0 && d == 0 ? "失败，knote 被留下，内核不认识 0x200" : "失败，结果出乎意料");
	return !ok;
}

static dispatch_queue_t Q, A;
static atomic_int q_busy, released, t_in;
static int round_no;

static void
early(const char *who)
{
	/* 队列里已经挂着失效的栈上对象，马上退出，免得崩溃盖住这条信息 */
	printf("%s: 失败，第 %d 轮 dispatch_sync 在底层队列还忙时就执行了（等待者被提前放行）\n", who, round_no);
	fflush(stdout);
	_exit(1);
}

static void
t_body(void *c)
{
	(void)c;
	if (atomic_load(&q_busy)) {
		early("2 提前放行");
	}
}
static void nop(void *c) { (void)c; }

static void *
t_main(void *c)
{
	*(uint64_t *)c = pthread_mach_thread_np(pthread_self());
	atomic_store(&t_in, 1);
	dispatch_sync_f(A, NULL, t_body);
	return NULL;
}
static void *w_main(void *c) { (void)c; dispatch_sync_f(A, NULL, nop); return NULL; }

static void
q_body(void *c)
{
	(void)c;
	atomic_store(&q_busy, 1);
	while (!atomic_load(&released)) {
		usleep(500);
	}
	atomic_store(&q_busy, 0);
}

/* 2：T 等 Q，W 等 A，Q 忙着的时候 T 不许执行 */
static void
check_sync(int rounds, int emulate)
{
	static uint64_t t_port;
	for (round_no = 1; round_no <= rounds; round_no++) {
		pthread_t t, w;
		atomic_store(&released, 0);
		atomic_store(&t_in, 0);
		dispatch_async_f(Q, NULL, q_body);
		while (!atomic_load(&q_busy)) {
			usleep(200);
		}
		pthread_create(&t, NULL, t_main, &t_port);
		while (!atomic_load(&t_in)) {
			usleep(200);
		}
		usleep(20000);
		if (emulate) {
			printf("手工发 0x188: 返回 %d\n",
			    wl((uint64_t)Q, t_port, EV_ADD | EV_DISABLE, WL_HINT & ~0x200, &t_port));
		}
		pthread_create(&w, NULL, w_main, NULL);
		usleep(30000);
		atomic_store(&released, 1);
		pthread_join(t, NULL);
		pthread_join(w, NULL);
	}
	printf("2 提前放行: 通过，%d 轮\n", rounds);
}

/* 3：不同 QoS 的线程和异步任务一起压，底层队列内必须互斥 */
#define INNER 4
static dispatch_queue_t inner[INNER];
static atomic_int inside;
static atomic_ulong done;
static atomic_bool stop;

static void
excl(void *c)
{
	(void)c;
	if (atomic_fetch_add(&inside, 1) != 0) {
		early("3 并发压力");
	}
	for (volatile int i = 0; i < 2000; i++) {
	}
	if (atomic_fetch_sub(&inside, 1) != 1) {
		early("3 并发压力");
	}
	atomic_fetch_add(&done, 1);
}

static void *
stress(void *c)
{
	static const qos_class_t qos[] = { QOS_CLASS_BACKGROUND, QOS_CLASS_UTILITY, QOS_CLASS_DEFAULT,
		                           QOS_CLASS_USER_INITIATED, QOS_CLASS_USER_INTERACTIVE };
	long id = (long)c;
	pthread_set_qos_class_self_np(qos[id % 5], 0);
	for (unsigned i = (unsigned)id; !atomic_load(&stop); i++) {
		if (i % 16 == 0) {
			dispatch_async_f(inner[(i / 16) % INNER], NULL, excl);
		}
		dispatch_sync_f(inner[i % INNER], NULL, excl);
		usleep(200);
	}
	return NULL;
}

static void
check_stress(int seconds)
{
	enum { N = 6 };
	pthread_t t[N];
	round_no = 0;
	for (long i = 0; i < N; i++) {
		pthread_create(&t[i], NULL, stress, (void *)i);
	}
	sleep((unsigned)seconds);
	atomic_store(&stop, true);
	for (int i = 0; i < N; i++) {
		pthread_join(t[i], NULL);
	}
	for (int i = 0; i < INNER; i++) {
		dispatch_sync_f(inner[i], NULL, nop);
	}
	printf("3 并发压力: 通过，%lu 次\n", atomic_load(&done));
}

int
main(int argc, char **argv)
{
	setvbuf(stdout, NULL, _IONBF, 0);
	Q = dispatch_queue_create("repro.cohort", NULL);
	A = dispatch_queue_create_with_target("repro.silo", NULL, Q);
	for (int i = 0; i < INNER; i++) {
		inner[i] = dispatch_queue_create_with_target("repro.inner", NULL, Q);
	}
	if (argc > 1 && !strcmp(argv[1], "--emulate")) {
		check_sync(1, 1);
		return 0;
	}
	int bad = check_raw();
	check_sync(50, 0);
	check_stress(10);
	return bad;
}
