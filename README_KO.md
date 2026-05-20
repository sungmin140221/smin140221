# 🚀 Type Writer AI

자체 대형 언어 모델을 갖춘 프로덕션급 AI 에이전트 시스템입니다.

**[English](README.md)** | **한국어**

## ✨ 특징

### 🤖 AI 모델
- **커스텀 Transformer 아키텍처** - 처음부터 구축
- **Rotary Position Embeddings (RoPE)** - 최신 위치 인코딩
- **멀티헤드 어텐션** - 병렬 처리
- **분산 학습** - 멀티 GPU 지원
- **혼합 정밀도 학습** - FP16/FP32 효율성

### 🔍 웹 통합
- **실시간 웹 검색** - Tavily API 연동
- **스마트 캐싱** - API 호출 감소
- **라이브 컨텍스트** - 최신 정보 기반 응답

### 💬 에이전트 기능
- **5가지 모드**:
  - 💬 채팅 - 일반 대화
  - 🔍 검색 - 웹 검색 기반 응답
  - 💻 코드 - 프로그래밍 지원
  - 📊 분석 - 데이터 분석
  - 🔬 연구 - 심층 연구

### 🖥️ 인터페이스
- **CLI** - Cursor AI 스타일 터미널
- **REST API** - FastAPI 웹 서버

## 🚀 빠른 시작

### 설치

**자동 설치 (추천):**
```bash
python install.py
```

**또는 수동 설치:**

```bash
# 1. 저장소 클론
git clone https://github.com/sungmin140221/smin140221.git
cd smin140221

# 2. 가상 환경 생성
python -m venv venv

# 3. 활성화 (Windows)
venv\Scripts\activate
# 또는 (Mac/Linux)
source venv/bin/activate

# 4. 의존성 설치
pip install -r requirements.txt

# 5. 환경 설정
cp .env.example .env
```

### 실행

**가장 간단한 방법:**
```bash
python run.py
```

**CLI 모드:**
```bash
python main.py cli
```

**API 서버:**
```bash
python main.py server --port 8000
```

**Docker:**
```bash
docker-compose up type-writer-cli
```

## 💬 CLI 명령어

실행 후 다음 명령어 사용:

```
/help              - 도움말
/mode CHAT         - 채팅 모드
/mode SEARCH       - 검색 모드
/mode CODE         - 코드 모드
/mode ANALYSIS     - 분석 모드
/mode RESEARCH     - 연구 모드
/clear             - 기록 삭제
/stats             - 통계
/save filename     - 저장
/exit              - 종료
```

## 🌐 API 사용

```bash
# 채팅
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"content": "안녕하세요!", "use_search": true}'

# 웹 검색
curl http://localhost:8000/search/AI%20뉴스

# 통계
curl http://localhost:8000/stats
```

## 📚 프로젝트 구조

```
smin140221/
├── src/
│   ├── agent.py              # AI 에이전트
│   ├── search.py             # 웹 검색
│   ├── memory.py             # 메모리
│   ├── model/
│   │   ├── architecture.py   # Transformer
│   │   └── training.py       # 학습
│   ├── data/
│   │   └── preprocessing.py  # 데이터 처리
│   └── ui/
│       ├── cli.py            # CLI
│       └── server.py         # API
├── model/
│   └── checkpoints/          # 체크포인트
├── data/
│   ├── raw/                  # 원본 데이터
│   └── processed/            # 처리된 데이터
├── main.py                   # 진입점
├── run.py                    # 간단 실행
├── install.py                # 설치
├── config.yaml               # 설정
└── requirements.txt          # 의존성
```

## ⚙️ 설정

`config.yaml`로 모델 설정:

```yaml
model:
  vocab_size: 50000
  hidden_dim: 768
  num_layers: 12
  num_heads: 12
  max_seq_length: 4096

training:
  batch_size: 32
  learning_rate: 0.0001
  epochs: 10
```

## 📊 모델 학습

```bash
# 데이터 전처리
python main.py preprocess --dataset wikitext

# 모델 학습 (GPU 필요)
python main.py train --config config.yaml --device cuda

# 멀티 GPU 학습
torchrun --nproc_per_node=8 main.py train --config config.yaml
```

## 🐛 트러블슈팅

### Python을 찾을 수 없음
```bash
python3 install.py
```

### CUDA 오류
```bash
# CPU로 실행
python main.py cli
```

### 메모리 부족
`config.yaml`에서 `batch_size` 줄이기

## 📖 더 알아보기

- [전체 영문 문서](README.md)
- [빠른 시작 가이드](QUICKSTART.md)
- 모델: `src/model/architecture.py`
- 에이전트: `src/agent.py`

## 📝 라이선스

MIT License

## 🤝 기여

Pull Request 환영합니다!

## 📞 지원

- GitHub Issues
- README의 Troubleshooting 섹션

---

**Type Writer AI와 함께 즐거운 개발 되세요!** 🎉
