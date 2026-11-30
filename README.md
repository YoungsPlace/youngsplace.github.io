# YoungsPlace · 공부 아카이브

[YoungsPlace](https://youngsplace.github.io/)에 논문 리뷰, 기술 노트, 스터디 기록을 올립니다. 사진 기록과 서재는 블로그 하단에서 열 수 있습니다.

## GitHub에서 글 쓰기

1. 논문 한 편을 리뷰할 때는 `content/papers`, 기술 자료를 읽거나 직접 실험한 내용을 쓸 때는 `content/notes`를 엽니다. 스터디의 다음 글은 해당 스터디 폴더에 추가합니다. 사진은 `content/journal`, 독서 기록은 `content/books`에 넣습니다.
2. Add file → Create new file을 누르고 `글이름/index.md`로 만듭니다.
3. 아래 형식으로 작성한 뒤 Commit changes로 저장합니다. 자동 게시에 잠시 시간이 걸립니다.

```markdown
---
title: "오늘 배운 것"
date: 2026-10-24
draft: false
summary: "한 줄 소개"
tags: ["CUDA"]
math: true
---
## 질문

## 이해한 것

## 다음에 확인할 것
```

사진은 index.md와 같은 폴더에 업로드하고 `![사진 설명](photo.jpg)`로 넣습니다. 대표 사진은 `feature.jpg`로 저장합니다. `draft: true`는 블로그에서만 제외하며, 공개 GitHub 저장소의 원본은 누구나 볼 수 있습니다. 비공개 초안은 Mac에만 보관하세요.

태그에는 Radar, LLM, NVIDIA처럼 본문에서 다룬 주제를 적습니다. 논문 리뷰의 기본 틀은 `archetypes/papers.md`에 있습니다. 수식·코드·그래프 예시는 [YoungsPlace 글쓰기 매뉴얼](https://youngsplace.github.io/notes/writing-guide/)에 있습니다.

새 스터디를 시작할 때는 `content/스터디이름/_index.md`의 상단 설정에 제목과 함께 `studyGroup: 실습` 또는 `studyGroup: 자격증`을 적습니다. [스터디 목록](https://youngsplace.github.io/studies/)에 해당 그룹으로 표시됩니다.

다른 채널에 소개할 때는 같은 글에서 결과 한 가지를 골라 카드나 짧은 영상으로 풀고, 전체 실험 조건과 출처를 볼 수 있는 블로그 글 주소를 남깁니다.

## 내 컴퓨터에서 미리보기

Hugo Extended 0.167.0을 사용합니다. 저장소를 내려받은 뒤 테마를 준비하세요.

```sh
mkdir -p themes/blowfish
curl -fL https://github.com/nunocoracao/blowfish/archive/ebe683e9c2668972b71bc011e61e0004ff8e7689.tar.gz | tar -xz --strip-components=1 -C themes/blowfish
hugo server -D
```

새 글: `hugo new content papers/논문이름/index.md`. 빌드: `hugo --minify`.

테마는 공식 MIT 라이선스에 따라 사용합니다. 테마 원본과 라이선스: https://github.com/nunocoracao/blowfish
