# 🚀 Type Writer AI - 빠른 시작 가이드

## 📋 요구사항

- Python 3.8 이상
- Git
- Tavily API 키 (선택사항 - 웹 검색 기능용)

## ⚡ 3분 안에 시작하기

### **Windows 사용자**

```bash
# 1. 저장소 클론
git clone https://github.com/sungmin140221/smin140221.git
cd smin140221

# 2. setup.bat 더블클릭 또는 실행
setup.bat

# 3. Type Writer AI 시작
python main.py cli
```

### **Mac/Linux 사용자**

```bash
# 1. 저장소 클론
git clone https://github.com/sungmin140221/smin140221.git
cd smin140221

# 2. setup.sh 실행
chmod +x setup.sh
./setup.sh

# 3. 가상 환경 활성화
source venv/bin/activate

# 4. Type Writer AI 시작
python main.py cli
```

### **Docker 사용자 (가장 간단!)**

```bash
# 1. 저장소 클론
git clone https://github.com/sungmin140221/smin140221.git
cd smin140221

# 2. 환경 파일 설정
cp .env.example .env
# .env 파일 편집 (선택사항)

# 3. Docker로 실행
docker-compose up type-writer-cli
```

---

## 💬 CLI 사용법

실행 후 다음과 같이 사용할 수 있습니다:

```
You: 안녕하세요!
Assistant: 안녕하세요! 무엇을 도와드릴까요?

/mode search     ← 검색 모드로 변경
/help            ← 도움말 보기
/stats           ← 통계 표시
/save            ← 대화 저장
/exit            ← 종료
```

---

## 🌐 API 서버 사용

```bash
# 서버 시작
python main.py server --port 8000

# 다른 터미널에서 테스트
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"content": "Hello!", "use_search": true}'
```

---

## 🔧 환경 설정

`.env` 파일을 수정하여 설정 변경:

```env
TAVILY_API_KEY=your_key_here  # 웹 검색용
DEVICE=cuda                    # GPU 사용 (cuda/cpu)
BATCH_SIZE=32                  # 배치 크기
```

---

## ⚙️ 모델 학습 (선택)

```bash
# 데이터 전처리
python main.py preprocess --dataset wikitext

# 모델 학습 (GPU 필요)
python main.py train --config config.yaml --device cuda
```

---

## 🐛 트러블슈팅

### Python을 찾을 수 없음
```bash
# Python 설치 확인
python --version

# Python3 사용 (Mac/Linux)
python3 main.py cli
```

### CUDA 오류
```bash
# CPU로 실행
python main.py cli

# 또는 config.yaml에서 device: cpu로 변경
```

### 메모리 부족
```yaml
# config.yaml에서 수정
training:
  batch_size: 16  # 32 대신 16
```

---

## 📚 더 알아보기

- 전체 문서: [README.md](README.md)
- 모델 구조: `src/model/architecture.py`
- 에이전트: `src/agent.py`
- 설정: `config.yaml`

---

## 🤝 문제 발생 시

1. GitHub Issues에 보고
2. README.md의 Troubleshooting 섹션 확인
3. Docker 사용 시도

---

**즐거운 사용 되세요!** 🎉
