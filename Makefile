CC=			gcc
CFLAGS=		-g -Wall -Wc++-compat -O2
CXXFLAGS=	-g -Wall -O2 -DNDEBUG -DBOOST_UBLAS_NDEBUG
KERNEL_CFLAGS=	-g -Wall -Wextra -O3 -mcpu=native
PROG=		matmul
#CBLAS=		$(HOME)/OpenBLAS
#CBLAS=		accelerate

ifdef CBLAS
ifeq ($(CBLAS),accelerate)
	CPPFLAGS=-DHAVE_CBLAS -DHAVE_ACCELERATE -DACCELERATE_NEW_LAPACK
	LIBS=-framework Accelerate
else
	CPPFLAGS=-DHAVE_CBLAS
	INCLUDES=-I$(CBLAS)/include
	LIBS=-L$(CBLAS)/lib -lopenblas
endif
endif

ifdef BOOST
	INCLUDES+=-I$(BOOST)/include
endif

ifdef EIGEN3
	INCLUDES+=-I$(EIGEN3)
endif

KERNEL_SRCS=$(wildcard kernels/*.c)
KERNEL_OBJS=$(KERNEL_SRCS:.c=.o)

.SUFFIXES:.c .cpp .o
.DEFAULT_GOAL:=all
.PHONY:all clean test calibrate

.c.o:
		$(CC) -c $(CFLAGS) $(CPPFLAGS) -I. $(INCLUDES) $< -o $@

.cpp.o:
		$(CXX) -c $(CXXFLAGS) $(CPPFLAGS) $(INCLUDES) $< -o $@

# ARM64 kernels are compiled with their own flags (-O3 -mcpu=native) so that the
# upstream algorithms keep the upstream -O2 build and stay a fair baseline.
$(KERNEL_OBJS): %.o: %.c
		$(CC) -c $(KERNEL_CFLAGS) $(CPPFLAGS) $< -o $@

$(KERNEL_OBJS) matmul.o tests/test_correctness.o: kernels/sgemm_arm64.h kernels/sgemm_v4_tuned.h kernels/sgemm_int8.h

all:$(PROG)

$(PROG):matmul.o $(KERNEL_OBJS)
		$(CC) $^ -o $@ $(LIBS)

matmul-boost:matmul-boost.o
		$(CXX) $< -o $@ $(LIBS)

matmul-eigen:matmul-eigen.o
		$(CXX) $< -o $@ $(LIBS)

tests/test_correctness:tests/test_correctness.o $(KERNEL_OBJS)
		$(CC) $^ -o $@ $(LIBS)

tools/calibrate.o: tools/calibrate.c
		$(CC) -c $(KERNEL_CFLAGS) $< -o $@

tools/calibrate: tools/calibrate.o
		$(CC) $< -o $@

test:tests/test_correctness
		./tests/test_correctness

calibrate: tools/calibrate
		./tools/calibrate 5

clean:
		rm -fr gmon.out *.o a.out $(PROG) matmul_accel matmul_o3 *~ *.a *.dSYM session* kernels/*.o tests/*.o tests/test_correctness tools/*.o tools/calibrate
