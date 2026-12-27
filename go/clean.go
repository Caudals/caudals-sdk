package caudals

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"unicode/utf8"
)

const (
	maxText    = 256 * 1024
	cutMark    = "…[truncated]"
	maskFailed = "[masking failed]"
)

// clean is a copy of value as JSON, with every text masked and cut to size.
func (c *Client) clean(value any) (out any) {
	defer func() {
		if recover() != nil {
			out = "[not serializable]"
		}
	}()
	if err, ok := value.(error); ok {
		if _, own := value.(json.Marshaler); !own {
			return c.text(err.Error())
		}
	}
	raw, err := encode(value)
	if err != nil {
		return c.text(fmt.Sprintf("%.2000s", fmt.Sprintf("%v", value)))
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	if decoder.Decode(&out) != nil {
		return nil
	}
	return c.walk(out)
}

func (c *Client) walk(value any) any {
	switch v := value.(type) {
	case string:
		return c.text(v)
	case []any:
		for i := range v {
			v[i] = c.walk(v[i])
		}
	case map[string]any:
		for key := range v {
			v[key] = c.walk(v[key])
		}
	}
	return value
}

func (c *Client) text(value string) (out string) {
	if c.mask != nil && value != "" {
		defer func() {
			if failure := recover(); failure != nil {
				c.badMask.Do(func() { c.log.Warn("caudals: the mask panicked, so texts are replaced", "panic", failure) })
				out = maskFailed
			}
		}()
		value = c.mask(value)
	}
	return cut(value)
}

func cut(value string) string {
	value = strings.ToValidUTF8(value, "\uFFFD")
	if len(value) <= maxText {
		return value
	}
	keep := maxText - len(cutMark)
	for keep > 0 && !utf8.RuneStart(value[keep]) {
		keep--
	}
	return value[:keep] + cutMark
}

func encode(value any) ([]byte, error) {
	var buffer bytes.Buffer
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(value); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buffer.Bytes(), "\n"), nil
}
